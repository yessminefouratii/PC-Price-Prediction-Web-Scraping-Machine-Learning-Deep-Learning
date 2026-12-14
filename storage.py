"""Stockage incremental des annonces dans un fichier CSV.

Fonctions :
- chargement / reprise d'un CSV existant ;
- deduplication par lien ;
- ajout de nouvelles annonces ;
- sauvegarde atomique (fichier temporaire puis remplacement) ;
- sauvegarde de secours raw.csv.bak.
"""

import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd


class CSVStorage:
    """Gere data/raw.csv sans perdre les donnees deja scrapees."""

    def __init__(self, path, columns, logger):
        self.path = Path(path)
        self.columns = list(columns)
        self.log = logger
        self.rows = []
        self.seen = set()
        self.dirty = False
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Chargement / reprise
    # ------------------------------------------------------------------
    def load(self):
        """Charge le CSV existant et retourne le nombre de lignes."""
        if not self.path.exists():
            self.log.info("Aucun fichier existant : %s", self.path)
            return 0

        try:
            df = pd.read_csv(self.path, encoding="utf-8")
        except pd.errors.EmptyDataError:
            self.log.warning("CSV vide : %s", self.path)
            return 0
        except Exception as exc:
            self.log.error("Lecture impossible de %s : %s", self.path, exc)
            return 0

        # Migration : ajoute les colonnes manquantes (anciens CSV a 9 colonnes)
        for column in self.columns:
            if column not in df.columns:
                df[column] = ""

        # Categories manquantes : deduites de l'URL
        if "category" in df.columns:
            missing = df["category"].isna() | (df["category"].astype(str) == "")
            for index in df.index[missing]:
                url = str(df.at[index, "link"])
                parts = [p for p in urlparse(url).path.split("/") if p]
                if len(parts) >= 2 and parts[0] == "item":
                    df.at[index, "category"] = parts[1]

        df = df[self.columns]
        before = len(df)
        df = df.drop_duplicates(subset=["link"], keep="first")
        df = df.astype(object).where(pd.notna(df), "")

        self.rows = df.to_dict("records")
        self.seen = {
            str(row.get("link", "")).strip()
            for row in self.rows
            if str(row.get("link", "")).strip()
        }
        self.dirty = False

        removed = before - len(df)
        self.log.info(
            "Reprise : %s lignes chargees (%s doublon(s) retire(s))",
            len(self.rows),
            removed,
        )
        return len(self.rows)

    # ------------------------------------------------------------------
    # Ajout
    # ------------------------------------------------------------------
    def contains(self, link):
        return str(link).strip() in self.seen

    def add(self, row):
        """Ajoute une annonce si son lien n'est pas deja present."""
        link = str((row or {}).get("link", "")).strip()
        if not link:
            return False
        if link in self.seen:
            return False

        clean_row = {column: row.get(column, "") for column in self.columns}
        self.rows.append(clean_row)
        self.seen.add(link)
        self.dirty = True
        return True

    # ------------------------------------------------------------------
    # Sauvegarde
    # ------------------------------------------------------------------
    def save(self, force=False):
        """Ecrit le CSV de facon atomique. Retourne True si succes."""
        if not self.dirty and not force and self.path.exists():
            return True

        df = pd.DataFrame(self.rows, columns=self.columns)
        df = df.astype(object).where(pd.notna(df), "")

        tmp_path = self.path.with_name(self.path.name + ".tmp")
        try:
            df.to_csv(tmp_path, index=False, encoding="utf-8")
        except Exception as exc:
            self.log.error("Ecriture temporaire impossible : %s", exc)
            return False

        # Copie de secours de l'ancien fichier
        if self.path.exists():
            try:
                shutil.copy2(self.path, self.path.with_name(self.path.name + ".bak"))
            except Exception as exc:
                self.log.warning("Backup impossible : %s", exc)

        # Remplacement atomique (resiste aux verrous Excel via retentatives)
        for attempt in range(1, 6):
            try:
                os.replace(tmp_path, self.path)
                self.dirty = False
                self.log.info(
                    "Sauvegarde : %s lignes -> %s", len(self.rows), self.path
                )
                return True
            except PermissionError:
                self.log.warning(
                    "Fichier verrouille (Excel ouvert ?) - essai %s/5", attempt
                )
                time.sleep(2)
            except Exception as exc:
                self.log.error("Remplacement impossible : %s", exc)
                break

        self.log.error(
            "Sauvegarde echouee. Les donnees restent dans %s", tmp_path
        )
        return False

    # ------------------------------------------------------------------
    # Remise a zero
    # ------------------------------------------------------------------
    def reset(self, backup=True):
        """Vide le dataset. L'ancien fichier est renomme, pas supprime."""
        if self.path.exists() and backup:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = self.path.with_name(f"raw_backup_{stamp}.csv")
            try:
                shutil.move(str(self.path), str(backup_path))
                self.log.info("Ancien dataset deplace vers %s", backup_path)
            except Exception as exc:
                self.log.warning("Deplacement de l'ancien CSV impossible : %s", exc)

        self.rows = []
        self.seen = set()
        self.dirty = True
        self.log.info("Dataset remis a zero.")

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    def summary(self):
        """Retourne quelques statistiques sur le contenu stocke."""
        total = len(self.rows)
        with_price = 0
        with_location = 0

        for row in self.rows:
            price = row.get("price", "")
            if price not in ("", None) and not (
                isinstance(price, float) and pd.isna(price)
            ):
                with_price += 1
            if str(row.get("location", "")).strip():
                with_location += 1

        return {
            "total": total,
            "with_price": with_price,
            "with_location": with_location,
        }

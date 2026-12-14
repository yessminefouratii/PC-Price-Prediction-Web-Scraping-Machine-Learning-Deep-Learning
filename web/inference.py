# -*- coding: utf-8 -*-
"""Moteur d'inférence de l'application PC Price AI.

Ce module reproduit exactement le feature engineering du notebook
`tayara2.ipynb` (section 6), puis applique le préprocesseur sauvegardé
(`data/preprocessor.pkl`) et le modèle final (`models/best_model.pkl`).

Il est volontairement séparé de l'interface Streamlit pour pouvoir être
testé unitairement et réutilisé (API, script, notebook...).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constantes métier (identiques au notebook)
# ---------------------------------------------------------------------------
ETAT_ORDRE = {"inconnu": 0, "bon": 1, "tres_bon": 2, "comme_neuf": 3, "neuf": 4}
GAMING_GPU = {"rtx", "gtx", "rx"}
DEDICATED_GPU = {"rtx", "gtx", "gt", "mx", "rx", "radeon", "quadro"}
PRO_GAMMES = {
    "thinkpad", "latitude", "elitebook", "probook", "precision", "zbook",
    "prodesk", "elitedesk", "optiplex", "thinkcentre",
}
PRO_MOTS = re.compile(
    r"\b(professionnel|professionnelle|workstation|entreprise|business|thinkpad|"
    r"latitude|elitebook|probook|precision|zbook|prodesk|elitedesk|optiplex|"
    r"thinkcentre)\b"
)
GAMING_MOTS = re.compile(r"\b(gamer|gaming|jeu|jeux|rtx|gtx|radeon rx)\b")
SANS_GENERATION = {
    "core2duo", "core2quad", "pentium", "celeron", "xeon", "athlon", "atom",
    "dual_core", "amd_a", "core_m", "m1", "m2", "m3", "m4", "m5", "m6",
}


# ---------------------------------------------------------------------------
# Entrée utilisateur
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ListingInputs:
    """Toutes les informations saisies dans l'interface."""

    type_pc: str = "portable"
    marque: str = "hp"
    gamme: str = "autre"
    etat: str = "bon"
    cpu_marque: str = "intel"
    cpu_famille: str = "i5"
    cpu_generation: int = 8
    ram_go: int = 8
    type_stockage: str = "ssd"
    ssd_go: int = 512
    hdd_go: int = 0
    gpu_serie: str = "integre"
    gpu_numero: int = 0
    ecran_pouces: float = 15.6
    ecran_hz: int = 60
    tactile: bool = False
    ecran_inclus: bool | None = None
    os: str = "windows_11"
    location: str = "tunis"
    region_groupee: str = "autre"
    garantie: bool = False
    vendeur_pro: bool = False
    nb_annonces_vendeur: int = 1
    defaut: bool = False
    batterie_hs: bool = False
    age_jours: int = 15
    titre: str = ""
    description: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _median(config: dict, key: str, fallback: float) -> float:
    return float(config.get("num_defaults", {}).get(key, {}).get("median", fallback))


def _as_int(value, default=0) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _as_float(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_feature_row(
    inputs: ListingInputs,
    config: dict,
    input_columns: list[str],
) -> pd.DataFrame:
    """Construit la ligne de 54 features brutes attendue par le préprocesseur.

    Les features dérivées sont recalculées avec les mêmes règles que dans le
    notebook : type de stockage, ratio stockage/RAM, indicateurs de manque,
    flags gaming/pro/Apple, âge, longueurs de texte, etc.
    """
    # --- Valeurs de base -------------------------------------------------
    type_pc = inputs.type_pc or "inconnu"
    marque = inputs.marque or "inconnu"
    gamme = inputs.gamme or "inconnue"
    etat = inputs.etat if inputs.etat in ETAT_ORDRE else "inconnu"
    cpu_famille = inputs.cpu_famille or "inconnu"
    cpu_marque = inputs.cpu_marque or "inconnu"
    gpu_serie = inputs.gpu_serie or "inconnu"

    ram = max(1, _as_int(inputs.ram_go, 8))
    ssd = max(0, _as_int(inputs.ssd_go, 0))
    hdd = max(0, _as_int(inputs.hdd_go, 0))

    # --- Type de stockage cohérent avec les capacités --------------------
    if ssd > 0 and hdd > 0:
        type_stockage = "ssd_hdd"
    elif ssd > 0:
        type_stockage = "ssd"
    elif hdd > 0:
        type_stockage = "hdd"
    elif inputs.type_stockage in {"ssd", "hdd", "ssd_hdd", "emmc", "inconnu"}:
        type_stockage = inputs.type_stockage
    else:
        type_stockage = "inconnu"

    stockage_saisi = ssd + hdd
    if stockage_saisi > 0:
        stockage_total = stockage_saisi
    elif type_stockage == "emmc":
        stockage_total = 64
    else:
        stockage_total = _median(config, "stockage_total_go", 512)

    # --- Écran ------------------------------------------------------------
    ecran = _as_float(inputs.ecran_pouces, 15.6)
    if type_pc == "portable" and ecran < 10:
        ecran = _median(config, "ecran_pouces", 15.6)
    if type_pc == "tout_en_un" and ecran < 10:
        ecran = _median(config, "ecran_pouces", 15.6)
    ecran = float(np.clip(ecran, 0, 34))
    if type_pc in {"portable", "tout_en_un"}:
        ecran_inclus = False
    elif type_pc == "fixe":
        # Même règle que le notebook : un fixe sans écran inclus n'a pas de
        # taille d'écran (0 pouce), et inversement.
        if inputs.ecran_inclus is False or ecran <= 0:
            ecran_inclus = False
            ecran = 0.0
        else:
            ecran_inclus = True
    else:
        ecran_inclus = bool(inputs.ecran_inclus)

    hz = _as_int(inputs.ecran_hz, 60)
    if hz < 50 or hz > 400:
        hz = 60

    # --- GPU --------------------------------------------------------------
    gpu_dedie = gpu_serie in DEDICATED_GPU
    gpu_numero = _as_int(inputs.gpu_numero, 0) if gpu_dedie else 0
    if gpu_dedie and gpu_numero <= 0:
        gpu_numero = _as_int(
            config.get("gpu_numero_by_serie", {}).get(gpu_serie, 0), 0
        )

    # --- CPU --------------------------------------------------------------
    cpu_generation = _as_int(inputs.cpu_generation, 0)
    if cpu_famille in SANS_GENERATION:
        cpu_generation = 0
    cpu_generation = int(np.clip(cpu_generation, 0, 16))

    # --- Annonce ----------------------------------------------------------
    age = int(np.clip(_as_int(inputs.age_jours, 15), 0, 365))
    date_publication = date.today() - timedelta(days=age)

    titre = (inputs.titre or "").strip()
    description = (inputs.description or "").strip()
    longueur_titre = len(titre) if titre else _median(config, "longueur_titre", 45)
    longueur_description = (
        len(description) if description else _median(config, "longueur_description", 180)
    )
    nb_mots = (
        len(description.split()) if description else _median(config, "nb_mots_description", 30)
    )

    texte = f"{titre} {description}".lower()
    est_gaming = int(gpu_serie in GAMING_GPU or bool(GAMING_MOTS.search(texte)))
    est_pro = int(gamme in PRO_GAMMES or bool(PRO_MOTS.search(texte)))
    est_apple = int(marque == "apple")

    nb_vendeur = int(np.clip(_as_int(inputs.nb_annonces_vendeur, 1), 1, 200))

    # --- Indicateurs de manque / cohérence -------------------------------
    gpu_inconnu = int(gpu_serie == "inconnu")
    stockage_type_inconnu = int(type_stockage == "inconnu")
    stockage_manquant = int(stockage_saisi == 0)
    ssd_manquant = int(type_stockage in {"ssd", "ssd_hdd"} and ssd == 0)
    hdd_manquant = int(type_stockage in {"hdd", "ssd_hdd"} and hdd == 0)
    gpu_numero_manquant = int(gpu_dedie and gpu_numero <= 0)

    a_ssd = int(ssd > 0 or type_stockage in {"ssd", "ssd_hdd"})
    a_hdd = int(hdd > 0 or type_stockage in {"hdd", "ssd_hdd"})

    ratio = float(np.clip(stockage_total / ram, 0, 400))

    # --- Ligne complète ---------------------------------------------------
    row = {
        # Catégories
        "type_pc": type_pc,
        "marque": marque,
        "gamme": gamme,
        "cpu_marque": cpu_marque,
        "cpu_famille": cpu_famille,
        "gpu_serie": gpu_serie,
        "type_stockage": type_stockage,
        "etat": etat,
        "os": inputs.os or "inconnu",
        "location": inputs.location or "inconnu",
        "region_groupee": inputs.region_groupee or "autre",
        # Numériques
        "cpu_generation": cpu_generation,
        "ram_go": ram,
        "ssd_go": ssd,
        "hdd_go": hdd,
        "stockage_total_go": stockage_total,
        "stockage_total_estime": 0,
        "stockage_go_log": float(np.log1p(stockage_total)),
        "ecran_pouces": ecran,
        "ecran_hz": hz,
        "gpu_numero": gpu_numero,
        "nb_annonces_vendeur": nb_vendeur,
        "nb_annonces_vendeur_log": float(np.log1p(nb_vendeur)),
        "age_jours": float(age),
        "mois_publication": int(date_publication.month),
        "jour_semaine": int(date_publication.weekday()),
        "longueur_titre": int(longueur_titre),
        "longueur_description": int(longueur_description),
        "nb_mots_description": int(nb_mots),
        "etat_ordre": ETAT_ORDRE[etat],
        "ratio_stockage_ram": ratio,
        # Booléens
        "tactile": int(bool(inputs.tactile)),
        "batterie_hs": int(bool(inputs.batterie_hs)),
        "defaut": int(bool(inputs.defaut)),
        "ecran_inclus": int(bool(ecran_inclus)),
        "garantie": int(bool(inputs.garantie)),
        "vendeur_pro": int(bool(inputs.vendeur_pro)),
        "gpu_dedie": int(gpu_dedie),
        "a_ssd": a_ssd,
        "a_hdd": a_hdd,
        "est_gaming": est_gaming,
        "est_pro": est_pro,
        "est_apple": est_apple,
        # Flags de valeurs manquantes
        "ram_manquant": 0,
        "stockage_manquant": stockage_manquant,
        "ecran_manquant": 0,
        "hz_manquant": 0,
        "cpu_gen_manquant": 0,
        "gpu_numero_manquant": gpu_numero_manquant,
        "gpu_inconnu": gpu_inconnu,
        "stockage_type_inconnu": stockage_type_inconnu,
        "ssd_manquant": ssd_manquant,
        "hdd_manquant": hdd_manquant,
        "ecran_inclus_inconnu": 0,
    }

    manquants = [c for c in input_columns if c not in row]
    if manquants:
        raise ValueError(f"Features manquantes pour le préprocesseur : {manquants}")

    return pd.DataFrame([{c: row[c] for c in input_columns}])


def predict_price(model, preprocessor, feature_row: pd.DataFrame) -> tuple[float, np.ndarray]:
    """Transforme la ligne brute et renvoie (prix estimé, matrice encodée)."""
    encoded = preprocessor.transform(feature_row)
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    encoded = np.asarray(encoded, dtype=float)
    prediction = float(model.predict(encoded)[0])
    return max(0.0, prediction), encoded


def predict_interval(prediction: float, metrics: dict) -> tuple[float, float]:
    """Fourchette empirique à 80 % à partir des résidus du jeu de test."""
    quantiles = metrics.get("residual_quantiles", {})
    bas = float(quantiles.get("0.1", -0.4 * prediction))
    haut = float(quantiles.get("0.9", 0.4 * prediction))
    return max(0.0, prediction + bas), max(0.0, prediction + haut)


# ---------------------------------------------------------------------------
# Explications locales (TreeSHAP via XGBoost)
# ---------------------------------------------------------------------------
def _parent_feature(encoded_name: str, config: dict) -> str:
    if encoded_name.startswith("missingindicator_"):
        return encoded_name.replace("missingindicator_", "", 1)
    if encoded_name in config.get("num_cols", []) or encoded_name in config.get("bool_cols", []):
        return encoded_name
    for col in sorted(config.get("cat_cols", []), key=len, reverse=True):
        if encoded_name.startswith(col + "_"):
            return col
    return encoded_name


def local_contributions(
    model,
    encoded: np.ndarray,
    config: dict,
    top_n: int = 10,
) -> pd.DataFrame:
    """Contributions locales regroupées par feature d'origine.

    XGBoost fournit des contributions de type TreeSHAP. Une contribution
    positive pousse le prix vers le haut, une contribution négative vers le bas.
    """
    import xgboost as xgb

    booster = model.get_booster()
    feature_names = list(config.get("feature_names", []))
    dmatrix = xgb.DMatrix(encoded, feature_names=feature_names)
    contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True))[0]

    valeurs = contribs[:-1]  # la dernière valeur est le biais du modèle
    grouped: dict[str, float] = {}
    for nom, valeur in zip(feature_names, valeurs):
        parent = _parent_feature(nom, config)
        grouped[parent] = grouped.get(parent, 0.0) + float(valeur)

    labels = config.get("labels", {})
    lignes = [
        {
            "feature": feature,
            "label": labels.get(feature, feature),
            "contribution": valeur,
            "abs": abs(valeur),
            "direction": "Augmente le prix" if valeur >= 0 else "Baisse le prix",
        }
        for feature, valeur in grouped.items()
    ]
    df = pd.DataFrame(lignes).sort_values("abs", ascending=False).head(top_n)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Annonces comparables
# ---------------------------------------------------------------------------
def find_similar_listings(
    df: pd.DataFrame,
    inputs: ListingInputs,
    prediction: float,
    k: int = 6,
) -> dict:
    """Retrouve des annonces proches (type, marque, famille CPU) du marché."""
    df = df[df["prix_final"].notna()].copy()
    if df.empty:
        return {"listings": df, "median": float("nan"), "count": 0, "scope": "aucune donnée"}

    essais = [
        (
            "même type, même marque et même famille CPU",
            (df["type_pc"] == inputs.type_pc)
            & (df["marque"] == inputs.marque)
            & (df["cpu_famille"] == inputs.cpu_famille),
        ),
        (
            "même type et même marque",
            (df["type_pc"] == inputs.type_pc) & (df["marque"] == inputs.marque),
        ),
        (
            "même type de PC",
            df["type_pc"] == inputs.type_pc,
        ),
    ]

    scope = essais[-1][0]
    sub = df
    for libelle, masque in essais:
        candidat = df[masque]
        if len(candidat) >= 3:
            sub, scope = candidat, libelle
            break

    # La médiane est calculée sur TOUTES les annonces comparables, pas seulement
    # sur les 6 plus proches affichées.
    mediane = float(sub["prix_final"].median()) if len(sub) else float("nan")
    total_scope = int(len(sub))

    proches = (
        sub.assign(_distance=(sub["prix_final"] - prediction).abs())
        .sort_values("_distance")
        .head(k)
        .drop(columns="_distance")
    )
    return {
        "listings": proches,
        "median": mediane,
        "count": int(len(proches)),
        "scope": scope,
        "total_scope": total_scope,
    }


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def format_dt(value: float) -> str:
    """Formate un montant en dinars avec séparateur français."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "— DT"
    return f"{value:,.0f}".replace(",", "\u202f") + " DT"


PRETTY = {
    # type_pc
    "portable": "Portable",
    "fixe": "Fixe / bureau",
    "tout_en_un": "Tout-en-un",
    "inconnu": "Inconnu",
    # marques
    "hp": "HP",
    "dell": "Dell",
    "lenovo": "Lenovo",
    "apple": "Apple",
    "asus": "ASUS",
    "acer": "Acer",
    "msi": "MSI",
    "samsung": "Samsung",
    "microsoft": "Microsoft",
    "toshiba": "Toshiba",
    "gigabyte": "Gigabyte",
    "discovery": "Discovery",
    "nec": "NEC",
    "assemble": "Assemblé",
    "autre": "Autre",
    # gammes
    "inconnue": "Non précisée",
    "macbook": "MacBook",
    "macbook_air": "MacBook Air",
    "macbook_pro": "MacBook Pro",
    "msi_thin": "MSI Thin",
    "thinkpad": "ThinkPad",
    "ideapad": "IdeaPad",
    "elitebook": "EliteBook",
    "probook": "ProBook",
    "prodesk": "ProDesk",
    "optiplex": "OptiPlex",
    "latitude": "Latitude",
    "vivobook": "VivoBook",
    "compaq": "Compaq",
    "tuf": "TUF Gaming",
    "vostro": "Vostro",
    "precision": "Precision",
    # CPU
    "intel": "Intel",
    "amd": "AMD",
    "qualcomm": "Qualcomm",
    "i3": "Intel Core i3",
    "i5": "Intel Core i5",
    "i7": "Intel Core i7",
    "i9": "Intel Core i9",
    "ryzen5": "AMD Ryzen 5",
    "ryzen7": "AMD Ryzen 7",
    "core2duo": "Intel Core 2 Duo",
    "core2quad": "Intel Core 2 Quad",
    "celeron": "Intel Celeron",
    "pentium": "Intel Pentium",
    "athlon": "AMD Athlon",
    "ultra7": "Intel Core Ultra 7",
    "m1": "Apple M1",
    "m2": "Apple M2",
    "m4": "Apple M4",
    "m5": "Apple M5",
    # GPU
    "integre": "Graphique intégré",
    "rtx": "NVIDIA RTX",
    "gtx": "NVIDIA GTX",
    "gt": "NVIDIA GT",
    "mx": "NVIDIA MX",
    "rx": "AMD RX",
    "radeon": "AMD Radeon",
    "quadro": "NVIDIA Quadro",
    # stockage
    "ssd": "SSD",
    "hdd": "HDD",
    "ssd_hdd": "SSD + HDD",
    "emmc": "eMMC",
    # état
    "neuf": "Neuf",
    "comme_neuf": "Comme neuf",
    "tres_bon": "Très bon",
    "bon": "Bon",
    # OS
    "windows_11": "Windows 11",
    "windows_10": "Windows 10",
    "windows": "Windows",
    "macos": "macOS",
    "linux": "Linux",
    # localisation
    "tunis": "Tunis",
    "ariana": "Ariana",
    "ben_arous": "Ben Arous",
    "la_manouba": "La Manouba",
    "sousse": "Sousse",
    "sfax": "Sfax",
    "kairouan": "Kairouan",
    "nabeul": "Nabeul",
    "monastir": "Monastir",
    "bizerte": "Bizerte",
    "gabes": "Gabès",
    "jendouba": "Jendouba",
    "medenine": "Médenine",
    "mahdia": "Mahdia",
    "zaghouan": "Zaghouan",
    "gafsa": "Gafsa",
    "kasserine": "Kasserine",
    "sidi_bouzid": "Sidi Bouzid",
    "beja": "Béja",
    "kebili": "Kébili",
    "tozeur": "Tozeur",
    "tataouine": "Tataouine",
    # quartiers
    "autre": "Autre",
    "tunis_belvedere": "Tunis – Belvédère",
    "centre_ville_lafayette": "Centre-ville – Lafayette",
    "kalaa_sghira": "Kalâa Sghira",
    "sakiet_ezzit": "Sakiet Ezzit",
    "la_marsa": "La Marsa",
    "akouda": "Akouda",
    "boumhel": "Boumhel",
    "le_bardo": "Le Bardo",
    "menzah": "Menzah",
}


def pretty(value: str) -> str:
    """Libellé lisible pour une modalité brute."""
    return PRETTY.get(str(value), str(value).replace("_", " ").title())

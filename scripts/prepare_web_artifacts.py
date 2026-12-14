# -*- coding: utf-8 -*-
"""Prepare les artefacts necessaires a l'application Streamlit.

Sorties :
  - models/app_config.json : modalites, statistiques, metriques, importances
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

# ---------------------------------------------------------------------------
# 1. Donnees, modele, preprocesseur
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA / "dernierversion_ml.csv", low_memory=False)
X_train = pd.read_csv(DATA / "X_train.csv")
X_test = pd.read_csv(DATA / "X_test.csv")
y_train = pd.read_csv(DATA / "y_train.csv")["prix_final"]
y_test = pd.read_csv(DATA / "y_test.csv")["prix_final"]

model = joblib.load(MODELS / "best_model.pkl")
meta = json.loads((MODELS / "best_model_meta.json").read_text(encoding="utf-8"))
feature_names = json.loads((DATA / "feature_names.json").read_text(encoding="utf-8"))
model_columns = json.loads((DATA / "model_columns.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------------------
# 2. Metriques test + profil d'erreur (pour la fourchette de confiance)
# ---------------------------------------------------------------------------
pred_test = np.clip(model.predict(X_test), 0, None)
residus = y_test.to_numpy() - pred_test
abs_err = np.abs(residus)
metrics = {
    "MAE": float(mean_absolute_error(y_test, pred_test)),
    "RMSE": float(mean_squared_error(y_test, pred_test) ** 0.5),
    "R2": float(r2_score(y_test, pred_test)),
    "MSE": float(mean_squared_error(y_test, pred_test)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X_train.shape[1]),
    "residual_quantiles": {
        str(q): float(np.quantile(residus, q)) for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    },
    "abs_error_quantiles": {
        str(q): float(np.quantile(abs_err, q)) for q in [0.25, 0.50, 0.75, 0.90, 0.95]
    },
    "relative_abs_error_median": float(np.median(abs_err / np.maximum(y_test.to_numpy(), 1))),
}

# ---------------------------------------------------------------------------
# 3. Modalites categoriques vues a l'entrainement + prix median
# ---------------------------------------------------------------------------
cat_cols = model_columns["cat"]
categories = {}
for col in cat_cols:
    g = (
        df.groupby(col, dropna=False)["prix_final"]
        .agg(["count", "median"])
        .sort_values(["count", "median"], ascending=[False, True])
        .reset_index()
    )
    categories[col] = [
        {"value": str(row[col]), "count": int(row["count"]), "median_price": float(row["median"])}
        for _, row in g.iterrows()
    ]

# Gammes disponibles par marque (pour un menu coherent)
brand_gammes = {}
for marque, sub in df.groupby("marque"):
    vc = sub["gamme"].value_counts()
    brand_gammes[str(marque)] = [
        {"value": str(g), "count": int(c)} for g, c in vc.items() if str(g) != "inconnue"
    ]

# ---------------------------------------------------------------------------
# 4. Valeurs par defaut / bornes des numeriques
# ---------------------------------------------------------------------------
num_defaults = {}
for col in [
    "cpu_generation", "ram_go", "ssd_go", "hdd_go", "ecran_pouces", "ecran_hz",
    "gpu_numero", "nb_annonces_vendeur", "age_jours", "longueur_titre",
    "longueur_description", "nb_mots_description",
]:
    s = pd.to_numeric(df[col], errors="coerce")
    num_defaults[col] = {
        "median": float(s.median()),
        "q10": float(s.quantile(0.10)),
        "q90": float(s.quantile(0.90)),
        "min": float(s.min()),
        "max": float(s.max()),
    }

# ---------------------------------------------------------------------------
# 5. Importances globales GAGNEES, regroupees par feature d'origine
# ---------------------------------------------------------------------------
def parent_feature(encoded_name: str) -> str:
    """Retrouve la feature brute derriere une colonne encodee."""
    if encoded_name.startswith("missingindicator_"):
        return encoded_name.replace("missingindicator_", "", 1)
    if encoded_name in model_columns["num"] or encoded_name in model_columns["bool"]:
        return encoded_name
    for col in sorted(cat_cols, key=len, reverse=True):
        if encoded_name.startswith(col + "_"):
            return col
    return encoded_name


LABELS = {
    "cpu_generation": "Génération CPU",
    "ram_go": "RAM (Go)",
    "ssd_go": "SSD (Go)",
    "hdd_go": "HDD (Go)",
    "stockage_total_go": "Stockage total (Go)",
    "stockage_total_estime": "Stockage total estimé",
    "stockage_go_log": "Stockage (log)",
    "ecran_pouces": "Taille écran (pouces)",
    "ecran_hz": "Fréquence écran (Hz)",
    "gpu_numero": "Modèle GPU",
    "nb_annonces_vendeur": "Annonces du vendeur",
    "nb_annonces_vendeur_log": "Annonces vendeur (log)",
    "age_jours": "Ancienneté (jours)",
    "mois_publication": "Mois de publication",
    "jour_semaine": "Jour de semaine",
    "longueur_titre": "Longueur du titre",
    "longueur_description": "Longueur description",
    "nb_mots_description": "Mots dans la description",
    "etat_ordre": "État (ordinal)",
    "ratio_stockage_ram": "Ratio stockage / RAM",
    "ram_manquant": "RAM manquante",
    "stockage_manquant": "Stockage manquant",
    "ecran_manquant": "Écran manquant",
    "hz_manquant": "Fréquence écran manquante",
    "cpu_gen_manquant": "Génération CPU manquante",
    "gpu_numero_manquant": "Numéro GPU manquant",
    "gpu_inconnu": "GPU inconnu",
    "stockage_type_inconnu": "Type de stockage inconnu",
    "ssd_manquant": "SSD manquant",
    "hdd_manquant": "HDD manquant",
    "ecran_inclus_inconnu": "Écran inclus inconnu",
    "type_pc": "Type de PC",
    "marque": "Marque",
    "gamme": "Gamme",
    "cpu_marque": "Marque CPU",
    "cpu_famille": "Famille CPU",
    "gpu_serie": "Série GPU",
    "type_stockage": "Type de stockage",
    "etat": "État",
    "os": "Système d'exploitation",
    "location": "Gouvernorat",
    "region_groupee": "Quartier / zone",
    "tactile": "Écran tactile",
    "batterie_hs": "Batterie HS",
    "defaut": "Défaut signalé",
    "ecran_inclus": "Écran inclus",
    "garantie": "Garantie",
    "vendeur_pro": "Vendeur professionnel",
    "gpu_dedie": "GPU dédié",
    "a_ssd": "Présence SSD",
    "a_hdd": "Présence HDD",
    "est_gaming": "Profil gaming",
    "est_pro": "Profil professionnel",
    "est_apple": "Apple",
}

booster = model.get_booster()
score = booster.get_score(importance_type="gain")
if not score:
    score = booster.get_score(importance_type="weight")

group_gain = {}
for feat, gain in score.items():
    parent = parent_feature(feat)
    group_gain[parent] = group_gain.get(parent, 0.0) + float(gain)

total_gain = sum(group_gain.values()) or 1.0
importances = sorted(
    [
        {"feature": f, "label": LABELS.get(f, f), "gain": g, "pct": 100 * g / total_gain}
        for f, g in group_gain.items()
    ],
    key=lambda d: d["gain"],
    reverse=True,
)

# Medianes utiles pour les valeurs par defaut / coherentes
gpu_numero_by_serie = {
    str(k): float(v)
    for k, v in df.loc[df["gpu_numero"] > 0].groupby("gpu_serie")["gpu_numero"].median().items()
}
cpu_generation_by_family = {
    str(k): float(v) for k, v in df.groupby("cpu_famille")["cpu_generation"].median().items()
}
ecran_pouces_by_type = {
    str(k): float(v) for k, v in df.groupby("type_pc")["ecran_pouces"].median().items()
}

# ---------------------------------------------------------------------------
# 6. Statistiques marche
# ---------------------------------------------------------------------------
prix = df["prix_final"].astype(float)
market = {
    "n_rows": int(len(df)),
    "price_mean": float(prix.mean()),
    "price_median": float(prix.median()),
    "price_min": float(prix.min()),
    "price_max": float(prix.max()),
    "price_q10": float(prix.quantile(0.10)),
    "price_q25": float(prix.quantile(0.25)),
    "price_q75": float(prix.quantile(0.75)),
    "price_q90": float(prix.quantile(0.90)),
    "n_portable": int(df["type_pc"].eq("portable").sum()),
    "n_fixe": int(df["type_pc"].eq("fixe").sum()),
    "n_tout_en_un": int(df["type_pc"].eq("tout_en_un").sum()),
    "n_inconnu": int(df["type_pc"].eq("inconnu").sum()),
}

# ---------------------------------------------------------------------------
# 7. Parametres du modele
# ---------------------------------------------------------------------------
params = model.get_params()
model_info = {
    "type": type(model).__name__,
    "name": meta.get("modele", "XGBoost"),
    "n_estimators": int(params.get("n_estimators", 0)),
    "max_depth": int(params.get("max_depth", 0) or 0),
    "learning_rate": float(params.get("learning_rate", 0)),
    "subsample": float(params.get("subsample") or 1.0),
    "colsample_bytree": float(params.get("colsample_bytree") or 1.0),
    "n_features": int(model.n_features_in_),
}

# ---------------------------------------------------------------------------
# 8. Metriques de selection (CV 5-fold des deux variantes XGBoost)
# ---------------------------------------------------------------------------
out = MODELS / "app_config.json"
existant = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
selection = existant.get("selection")

if selection is None or "--recompute-cv" in sys.argv:
    def cv_mae(modele, n_splits=5):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = []
        for tr, va in kf.split(X_train):
            m = clone(modele)
            m.fit(X_train.iloc[tr], y_train.iloc[tr])
            pred = np.clip(m.predict(X_train.iloc[va]), 0, None)
            scores.append(mean_absolute_error(y_train.iloc[va], pred))
        return float(np.mean(scores)), float(np.std(scores))

    base = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4,
                        subsample=0.9, random_state=42)
    ameliore = XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.03,
                            subsample=0.8, colsample_bytree=0.8, random_state=42)
    resultats = {}
    for nom, modele in [("base", base), ("ameliore", ameliore)]:
        moyenne, ecart = cv_mae(modele)
        modele.fit(X_train, y_train)
        pred = np.clip(modele.predict(X_test), 0, None)
        resultats[nom] = {
            "cv_mae": moyenne,
            "cv_std": ecart,
            "test_mae": float(mean_absolute_error(y_test, pred)),
            "test_rmse": float(mean_squared_error(y_test, pred) ** 0.5),
            "test_r2": float(r2_score(y_test, pred)),
        }
    selection = {
        "base_cv_mae": resultats["base"]["cv_mae"],
        "base_cv_std": resultats["base"]["cv_std"],
        "improved_cv_mae": resultats["ameliore"]["cv_mae"],
        "improved_cv_std": resultats["ameliore"]["cv_std"],
        "improved_test_mae": resultats["ameliore"]["test_mae"],
        "improved_test_rmse": resultats["ameliore"]["test_rmse"],
        "improved_test_r2": resultats["ameliore"]["test_r2"],
        "rule": "MAE de validation croisée 5-fold la plus faible sur le train",
    }
    print("CV recalculee :", selection)

# ---------------------------------------------------------------------------
# 9. Sauvegarde
# ---------------------------------------------------------------------------
config = {
    "model": model_info,
    "metrics": metrics,
    "selection": selection,
    "market": market,
    "categories": categories,
    "brand_gammes": brand_gammes,
    "num_defaults": num_defaults,
    "gpu_numero_by_serie": gpu_numero_by_serie,
    "cpu_generation_by_family": cpu_generation_by_family,
    "ecran_pouces_by_type": ecran_pouces_by_type,
    "importances": importances,
    "labels": LABELS,
    "cat_cols": cat_cols,
    "num_cols": model_columns["num"],
    "bool_cols": model_columns["bool"],
    "feature_names": feature_names,
    "source": {
        "site": "Tayara.tn",
        "target": "prix_final (DT)",
        "train_test": "split stratifié 80/20 (620 / 155)",
        "selection": "validation croisée 5-fold sur le train, évaluation unique sur le test",
    },
}

out = MODELS / "app_config.json"
out.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

print("Artefact ecrit :", out, "|", out.stat().st_size, "octets")
print("\nMetriques test :", {k: round(v, 3) for k, v in metrics.items() if isinstance(v, (int, float))})
print("Fourchette residus 10-90 :", metrics["residual_quantiles"])
print("\nTop 12 importances (gain regroupe) :")
for imp in importances[:12]:
    print(f"  {imp['label']:32s} {imp['pct']:6.1f}%")
print("\nModalites :", {k: len(v) for k, v in categories.items()})
print("Marques -> gammes :", {k: [x['value'] for x in v] for k, v in brand_gammes.items()})

# -*- coding: utf-8 -*-
"""PC Price AI — application Streamlit de prédiction du prix des PC Tayara.

Lancement (depuis la racine du projet) :
    .venv-ds\\Scripts\\python.exe -m streamlit run web\\app.py
"""
from __future__ import annotations

import html
import json
import os
import sys
from datetime import date
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from inference import (  # noqa: E402
    DEDICATED_GPU,
    SANS_GENERATION,
    ListingInputs,
    build_feature_row,
    find_similar_listings,
    format_dt,
    local_contributions,
    predict_interval,
    predict_price,
    pretty,
)

ROOT = Path(os.environ.get("PC_PRICE_ROOT", str(APP_DIR.parent)))
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

PAGES = ["🎯 Estimation", "📊 Marché", "🧠 Modèle", "ℹ️ À propos"]
CONFIG: dict = {}

st.set_page_config(
    page_title="PC Price AI — Estimation PC Tayara",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
CSS = """
<style>
:root {
  --ink: #0f172a;
  --muted: #64748b;
  --line: #e2e8f0;
  --blue: #2563eb;
  --sky: #0ea5e9;
  --violet: #7c3aed;
  --green: #059669;
  --amber: #d97706;
}
html, body, [class*="css"] {
  font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
}
.stApp {
  background:
    radial-gradient(circle at 8% 0%, rgba(224,242,254,.9) 0, transparent 30%),
    radial-gradient(circle at 92% 4%, rgba(237,233,254,.8) 0, transparent 28%),
    #f8fafc;
}
.block-container { padding: 1.1rem 2.5rem 2.2rem 2.5rem; max-width: 1440px; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], .stDeployButton { display: none !important; }
h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.02em; }
p, label, li { color: #334155; }
[data-testid="stCaptionContainer"] { color: var(--muted); }

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0f172a 0%, #111c34 100%);
  border-right: 1px solid rgba(255,255,255,.06);
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p { color: #e2e8f0; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding: 10px 12px; border-radius: 12px; transition: background .15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebar"] label[data-selected="true"] {
  background: rgba(56,189,248,.16);
  box-shadow: inset 3px 0 0 #38bdf8;
}
.brand { display: flex; align-items: center; gap: 12px; padding: 6px 2px 18px 2px; }
.brand-mark {
  width: 42px; height: 42px; border-radius: 14px; display: grid; place-items: center;
  background: linear-gradient(135deg, #38bdf8, #6366f1); color: white;
  font-weight: 800; font-size: 15px; letter-spacing: -.5px;
  box-shadow: 0 8px 20px rgba(56,189,248,.25);
}
.brand-name { color: #fff; font-size: 17px; font-weight: 750; line-height: 1.1; }
.brand-sub { color: #94a3b8; font-size: 11px; margin-top: 3px; letter-spacing: .04em; text-transform: uppercase; }
.side-card {
  margin-top: 16px; padding: 16px; border-radius: 16px;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12);
}
.side-card-title { color: #7dd3fc; font-size: 10px; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }
.side-model { color: #fff; font-size: 20px; font-weight: 750; margin: 4px 0 10px 0; }
.side-row { display: flex; justify-content: space-between; gap: 12px; font-size: 12px; padding: 4px 0; color: #cbd5e1; }
.side-row b { color: #fff; font-weight: 650; }
.side-note { color: #94a3b8; font-size: 11px; line-height: 1.5; margin-top: 10px; }

/* Hero */
.hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 22px 28px;
  background: linear-gradient(120deg, #0f172a 0%, #1d4ed8 58%, #0ea5e9 100%);
  box-shadow: 0 24px 60px rgba(15,23,42,.24); margin-bottom: 16px;
}
.hero:after {
  content: ""; position: absolute; width: 320px; height: 320px; border-radius: 50%;
  right: -90px; top: -140px; background: rgba(255,255,255,.10);
}
.hero:before {
  content: ""; position: absolute; width: 180px; height: 180px; border-radius: 50%;
  right: 120px; bottom: -120px; background: rgba(56,189,248,.18);
}
.hero-eyebrow { color: #bae6fd; font-size: 11px; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
.hero h1 { color: #fff; font-size: clamp(1.55rem, 2.2vw, 2.05rem); line-height: 1.12; margin: 6px 0 6px 0; max-width: 900px; }
.hero p { color: #dbeafe; font-size: 13.5px; line-height: 1.5; max-width: 860px; margin: 0; }
.badges { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 12px; }
.badge {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 999px;
  background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.18);
  color: #f8fafc; font-size: 10.5px; font-weight: 650; backdrop-filter: blur(6px);
}

/* Cards */
.kpi {
  background: #fff; border: 1px solid var(--line); border-radius: 18px; padding: 16px 18px;
  box-shadow: 0 10px 26px rgba(15,23,42,.05); height: 100%;
}
.kpi-label { color: var(--muted); font-size: 10px; font-weight: 800; letter-spacing: .10em; text-transform: uppercase; }
.kpi-value { color: var(--ink); font-size: 24px; font-weight: 780; letter-spacing: -.04em; margin-top: 5px; line-height: 1.15; }
.kpi-sub { color: #94a3b8; font-size: 11px; margin-top: 4px; line-height: 1.35; }
.kpi.blue { border-top: 3px solid var(--blue); }
.kpi.violet { border-top: 3px solid var(--violet); }
.kpi.green { border-top: 3px solid var(--green); }
.kpi.amber { border-top: 3px solid var(--amber); }

.price-card {
  position: relative; overflow: hidden; border-radius: 22px; padding: 22px 22px;
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 70%, #0c4a6e 100%);
  color: #fff; box-shadow: 0 22px 50px rgba(15,23,42,.24);
}
.price-card:after {
  content: ""; position: absolute; width: 220px; height: 220px; border-radius: 50%;
  right: -80px; top: -100px; background: rgba(56,189,248,.2);
}
.price-eyebrow { color: #7dd3fc; font-size: 10px; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
.price-value {
  font-size: clamp(2.2rem, 4.1vw, 3.5rem); font-weight: 850; letter-spacing: -.055em;
  line-height: 1; margin: 9px 0 10px 0; white-space: nowrap;
}
.price-value span { font-size: 0.95rem; font-weight: 700; letter-spacing: 0; color: #bae6fd; margin-left: 5px; }
.price-range { color: #dbeafe; font-size: 12.5px; line-height: 1.5; }
.price-range b { color: #fff; }
.price-note { color: #94a3b8; font-size: 11px; margin-top: 12px; }
.price-pill {
  display: inline-block; padding: 3px 8px; border-radius: 999px; background: rgba(16,185,129,.18);
  border: 1px solid rgba(52,211,153,.35); color: #a7f3d0; font-size: 9.5px; font-weight: 700;
  letter-spacing: .04em; margin-bottom: 9px; white-space: nowrap;
}

.insight {
  display: flex; gap: 12px; align-items: flex-start; background: #fff; border: 1px solid var(--line);
  border-radius: 16px; padding: 14px 16px; box-shadow: 0 8px 22px rgba(15,23,42,.04);
}
.insight-icon { font-size: 20px; line-height: 1; }
.insight-title { color: var(--ink); font-size: 12px; font-weight: 750; }
.insight-text { color: #475569; font-size: 12px; line-height: 1.55; margin-top: 2px; }
.insight-sub { color: #94a3b8; font-size: 10px; margin-top: 5px; }
.stat-card {
  margin-top: 12px; background: #fff; border: 1px solid var(--line); border-radius: 16px;
  padding: 4px 16px; box-shadow: 0 8px 22px rgba(15,23,42,.04);
}
.stat-row {
  display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
  padding: 9px 0; border-bottom: 1px solid #f1f5f9;
}
.stat-row:last-child { border-bottom: none; }
.stat-row span { color: var(--muted); font-size: 11px; }
.stat-row b { color: var(--ink); font-size: 14px; font-weight: 750; white-space: nowrap; }
.drivers { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.chart-pair { display: none; }
.driver {
  display: inline-flex; align-items: center; gap: 8px; padding: 7px 11px;
  background: #fff; border: 1px solid var(--line); border-radius: 12px;
  color: #475569; font-size: 11px;
}
.driver b { font-size: 11.5px; font-weight: 750; }
.driver.up b { color: #dc2626; }
.driver.down b { color: #059669; }
.section-eyebrow { color: var(--muted); font-size: 10px; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; margin: 4px 0 8px 2px; }

.pill { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 10px; font-weight: 750; }
.pill-green { background: #dcfce7; color: #166534; }
.pill-amber { background: #fef3c7; color: #92400e; }
.pill-blue { background: #dbeafe; color: #1e40af; }

/* Tabs and controls */
.stTabs [role="tablist"] {
  gap: 4px; margin-bottom: 8px; flex-wrap: wrap; overflow: visible;
}
.stTabs [role="tab"] {
  border-radius: 11px; padding: 7px 10px; background: #eef2f7; border: 1px solid transparent;
  color: #475569; font-weight: 650; font-size: 11.5px; white-space: nowrap;
}
.stTabs [aria-selected="true"] { background: #dbeafe !important; border-color: #bfdbfe; color: #1d4ed8 !important; }
.stButton > button, .stDownloadButton > button {
  border-radius: 12px; font-weight: 650; border: 1px solid #cbd5e1; transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #60a5fa; color: #1d4ed8; transform: translateY(-1px); }
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #2563eb, #0ea5e9); border: none; color: white;
}
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
div[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 14px; background: #fff; }

/* Pipeline */
.pipeline { display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0 18px 0; }
.step {
  flex: 1; min-width: 150px; background: #fff; border: 1px solid var(--line);
  border-radius: 16px; padding: 16px; box-shadow: 0 8px 20px rgba(15,23,42,.04);
}
.step-num { color: #2563eb; font-size: 10px; font-weight: 850; letter-spacing: .12em; }
.step-title { color: var(--ink); font-size: 14px; font-weight: 750; margin: 4px 0 4px 0; }
.step-text { color: #64748b; font-size: 11px; line-height: 1.5; }
.footer {
  display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
  border-top: 1px solid var(--line); margin-top: 30px; padding-top: 14px;
  color: #94a3b8; font-size: 10px;
}
@media (max-width: 1200px) {
  .hero { padding: 20px 24px; }
  .price-card { padding: 18px 18px; }
  .price-value { font-size: clamp(2rem, 5.4vw, 2.9rem); }
  div[data-testid="stHorizontalBlock"]:has(.kpi):not(:has(.price-card)) {
    flex-wrap: wrap; gap: 8px !important;
  }
  div[data-testid="stHorizontalBlock"]:has(.kpi):not(:has(.price-card)) > div[data-testid="stColumn"] {
    width: calc(50% - 4px) !important; flex: 1 1 calc(50% - 4px) !important;
  }
  div[data-testid="stHorizontalBlock"]:has(.chart-pair) {
    flex-wrap: wrap; gap: 8px !important;
  }
  div[data-testid="stHorizontalBlock"]:has(.chart-pair) > div[data-testid="stColumn"] {
    width: 100% !important; flex: 1 1 100% !important;
  }
}
@media (max-width: 760px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .hero { padding: 18px 18px; }
  div[data-testid="stHorizontalBlock"]:has(.price-card) { flex-wrap: wrap; }
  div[data-testid="stHorizontalBlock"]:has(.price-card) > div[data-testid="stColumn"] {
    width: 100% !important; flex: 1 1 100% !important;
  }
  div[data-testid="stHorizontalBlock"]:has(.price-card) > div[data-testid="stColumn"]:has(.price-card) {
    order: 1;
  }
  div[data-testid="stHorizontalBlock"]:has(.price-card) > div[data-testid="stColumn"]:not(:has(.price-card)) {
    order: 2;
  }
  .price-value { font-size: 3rem; }
  div[data-testid="stHorizontalBlock"]:has(.kpi):not(:has(.price-card)) > div[data-testid="stColumn"] {
    width: 100% !important; flex: 1 1 100% !important;
  }
}
@media (max-width: 900px) {
  .hero { padding: 24px 22px; }
  .price-value { font-size: 2.6rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chargement des artefacts
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts() -> dict:
    required = {
        "config": MODELS_DIR / "app_config.json",
        "model": MODELS_DIR / "best_model.pkl",
        "preprocessor": DATA_DIR / "preprocessor.pkl",
    }
    manquants = [str(p) for p in required.values() if not p.exists()]
    if manquants:
        raise FileNotFoundError(
            "Artefacts manquants : " + ", ".join(manquants) + ". "
            "Exécutez d'abord le notebook tayara2.ipynb (sections 9 à 19)."
        )
    config = json.loads(required["config"].read_text(encoding="utf-8"))
    model = joblib.load(required["model"])
    preprocessor = joblib.load(required["preprocessor"])
    return {
        "config": config,
        "model": model,
        "preprocessor": preprocessor,
        "input_columns": list(preprocessor.feature_names_in_),
    }


@st.cache_data(show_spinner=False, ttl=3600)
def load_market(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["prix_final"] = pd.to_numeric(df["prix_final"], errors="coerce")
    df = df[df["prix_final"].notna()].copy()
    df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_comparison(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# État, presets et callbacks
# ---------------------------------------------------------------------------
DEFAULTS = {
    "type_pc": "portable",
    "marque": "hp",
    "gamme": "autre",
    "etat": "bon",
    "cpu_marque": "intel",
    "cpu_famille": "i5",
    "cpu_generation": 8,
    "ram_go": 8,
    "type_stockage": "ssd",
    "ssd_go": 512,
    "hdd_go": 0,
    "gpu_serie": "integre",
    "gpu_numero": 0,
    "ecran_pouces": 15.6,
    "ecran_hz": 60,
    "tactile": False,
    "ecran_inclus": True,
    "os": "windows_11",
    "location": "tunis",
    "region_groupee": "autre",
    "garantie": False,
    "vendeur_pro": False,
    "nb_annonces_vendeur": 1,
    "defaut": False,
    "batterie_hs": False,
    "age_jours": 15,
    "titre": "",
    "description": "",
}

PRESETS = {
    "Bureautique": {
        "type_pc": "portable", "marque": "hp", "gamme": "autre", "etat": "bon",
        "cpu_marque": "intel", "cpu_famille": "i5", "cpu_generation": 8,
        "ram_go": 8, "type_stockage": "ssd", "ssd_go": 512, "hdd_go": 0,
        "gpu_serie": "integre", "gpu_numero": 0, "ecran_pouces": 15.6,
        "ecran_hz": 60, "os": "windows_11", "location": "tunis",
        "age_jours": 15, "tactile": False, "garantie": False,
        "vendeur_pro": False, "defaut": False, "batterie_hs": False,
    },
    "Gaming": {
        "type_pc": "portable", "marque": "asus", "gamme": "tuf", "etat": "tres_bon",
        "cpu_marque": "intel", "cpu_famille": "i7", "cpu_generation": 12,
        "ram_go": 16, "type_stockage": "ssd", "ssd_go": 1000, "hdd_go": 0,
        "gpu_serie": "rtx", "gpu_numero": 3060, "ecran_pouces": 15.6,
        "ecran_hz": 144, "os": "windows_11", "location": "tunis",
        "age_jours": 7, "tactile": False, "garantie": False,
        "vendeur_pro": False, "defaut": False, "batterie_hs": False,
    },
    "Pro": {
        "type_pc": "portable", "marque": "lenovo", "gamme": "thinkpad", "etat": "tres_bon",
        "cpu_marque": "intel", "cpu_famille": "i7", "cpu_generation": 10,
        "ram_go": 16, "type_stockage": "ssd", "ssd_go": 512, "hdd_go": 0,
        "gpu_serie": "integre", "gpu_numero": 0, "ecran_pouces": 14.0,
        "ecran_hz": 60, "os": "windows_11", "location": "tunis",
        "age_jours": 5, "tactile": False, "garantie": True,
        "vendeur_pro": True, "defaut": False, "batterie_hs": False,
    },
    "Apple": {
        "type_pc": "portable", "marque": "apple", "gamme": "macbook_air", "etat": "comme_neuf",
        "cpu_marque": "apple", "cpu_famille": "m2", "cpu_generation": 0,
        "ram_go": 8, "type_stockage": "ssd", "ssd_go": 256, "hdd_go": 0,
        "gpu_serie": "integre", "gpu_numero": 0, "ecran_pouces": 13.3,
        "ecran_hz": 60, "os": "macos", "location": "tunis",
        "age_jours": 10, "tactile": False, "garantie": False,
        "vendeur_pro": False, "defaut": False, "batterie_hs": False,
    },
}


SAVE_PREFIX = "_saved_input_"


def snapshot_inputs() -> None:
    """Conserve les saisies quand l'utilisateur quitte la page Estimation."""
    for key in DEFAULTS:
        if key in st.session_state:
            st.session_state[SAVE_PREFIX + key] = st.session_state[key]


def restore_inputs() -> None:
    """Restaure les dernières saisies au retour sur la page Estimation."""
    for key in DEFAULTS:
        saved = st.session_state.get(SAVE_PREFIX + key)
        if saved is not None:
            st.session_state[key] = saved


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_preset(values: dict) -> None:
    for key, value in values.items():
        st.session_state[key] = value


# Listes fermées : tous les composants matériels se choisissent dans une liste.
GENERATIONS_CPU = list(range(0, 17))
GPU_NUMEROS = [
    0, 150, 250, 350, 385, 450, 550, 580, 720, 730, 1030, 1050, 1060, 1070,
    1080, 1500, 1650, 1660, 2050, 2060, 2070, 2080, 3050, 3060, 3070, 3080,
    3090, 4060, 4070, 4080, 4090, 5500, 5600, 5700, 5800, 6600, 6700, 6800,
    6900, 7600, 7700, 7800,
]
ECRAN_POUCES = [
    0.0, 10.1, 11.6, 12.5, 13.3, 13.6, 14.0, 14.2, 15.0, 15.4, 15.6,
    16.0, 17.3, 18.4, 21.5, 23.8, 24.0, 27.0, 32.0,
]
ECRAN_HZ = [50, 60, 75, 90, 100, 120, 144, 165, 180, 240, 300, 360]


def align_option(key: str, options: list) -> None:
    """Ramène une valeur mémorisée dans la liste proposée.

    Protège les listes fermées après une restauration de session ou un preset
    ancien : si la valeur n'existe plus, on choisit l'option la plus proche.
    """
    value = st.session_state.get(key)
    if value in options:
        return
    if isinstance(value, (int, float)) and all(
        isinstance(option, (int, float)) for option in options
    ):
        st.session_state[key] = min(options, key=lambda option: abs(option - value))
    else:
        st.session_state[key] = options[0]


def gamme_options(marque: str) -> list[str]:
    options = ["inconnue"]
    for item in CONFIG.get("brand_gammes", {}).get(marque, []):
        if item["value"] not in options:
            options.append(item["value"])
    if "autre" not in options:
        options.append("autre")
    return options


def sync_gamme() -> None:
    options = gamme_options(st.session_state.get("marque", "inconnu"))
    if st.session_state.get("gamme") not in options:
        st.session_state.gamme = options[0]


def sync_cpu_family() -> None:
    famille = st.session_state.get("cpu_famille", "inconnu")
    if famille in {"m1", "m2", "m3", "m4", "m5", "m6"}:
        st.session_state.cpu_marque = "apple"
        st.session_state.cpu_generation = 0
    elif famille.startswith("ryzen") or famille == "athlon":
        st.session_state.cpu_marque = "amd"
    elif famille in {"i3", "i5", "i7", "i9", "celeron", "pentium", "core2duo",
                     "core2quad", "ultra5", "ultra7"}:
        st.session_state.cpu_marque = "intel"
    if famille in SANS_GENERATION:
        st.session_state.cpu_generation = 0


def sync_gpu() -> None:
    serie = st.session_state.get("gpu_serie", "integre")
    if serie in DEDICATED_GPU and not st.session_state.get("gpu_numero"):
        valeur = CONFIG.get("gpu_numero_by_serie", {}).get(serie, 0)
        if valeur:
            st.session_state.gpu_numero = int(valeur)


# ---------------------------------------------------------------------------
# Composants visuels
# ---------------------------------------------------------------------------
def render_hero(title: str, subtitle: str, badges: list[str]) -> None:
    badges_html = "".join(
        f'<span class="badge">{html.escape(b)}</span>' for b in badges
    )
    st.markdown(
        f'<div class="hero"><div class="hero-eyebrow">PC Price AI · Tayara.tn</div>'
        f"<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>"
        f'<div class="badges">{badges_html}</div></div>',
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, sub: str = "", accent: str = "blue") -> None:
    st.markdown(
        f'<div class="kpi {accent}"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def format_num(value: float, decimals: int = 1) -> str:
    """Formate un nombre décimal à la française (virgule décimale)."""
    return f"{value:.{decimals}f}".replace(".", ",")


def format_pct(value: float, decimals: int = 1) -> str:
    """Formate un pourcentage à la française (virgule décimale)."""
    return f"{format_num(value, decimals)} %"


def format_generation(value: int) -> str:
    """Libellé lisible d'une génération de processeur."""
    return "Sans génération (Apple M, Core 2…)" if value == 0 else f"{value}ᵉ génération"


def format_ecran(value: float) -> str:
    """Libellé lisible d'une taille d'écran."""
    return "Sans écran (unité centrale)" if value == 0 else f"{format_num(value)} pouces"


def format_hz(value: int) -> str:
    """Libellé lisible d'une fréquence d'écran."""
    return "60 Hz (standard)" if value == 60 else f"{value} Hz"


def format_gpu(value: int) -> str:
    """Libellé lisible d'un numéro de GPU."""
    return "Aucun / GPU intégré" if value == 0 else f"Modèle {value}"


def style_chart(chart, height: int = 320):
    return (
        chart.properties(height=height)
        .configure_view(strokeOpacity=0)
        .configure_axis(
            gridColor="#eef2f7", labelColor="#475569", titleColor="#334155",
            domainColor="#cbd5e1", tickColor="#cbd5e1",
            labelFontSize=11, titleFontSize=11,
        )
        .configure_legend(labelColor="#475569", titleColor="#334155")
    )


def render_sidebar(config: dict) -> str:
    metriques = config["metrics"]
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-mark">PC</div><div>'
            '<div class="brand-name">PC Price AI</div>'
            '<div class="brand-sub">Tayara · Data Science</div></div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.markdown(
            f'<div class="side-card"><div class="side-card-title">Modèle final</div>'
            f'<div class="side-model">XGBoost</div>'
            f'<div class="side-row"><span>MAE test</span><b>{format_dt(metriques["MAE"])}</b></div>'
            f'<div class="side-row"><span>RMSE test</span><b>{format_dt(metriques["RMSE"])}</b></div>'
            f'<div class="side-row"><span>R² test</span><b>{format_num(metriques["R2"], 3)}</b></div>'
            f'<div class="side-row"><span>MAE CV 5-fold</span><b>{format_dt(config["selection"]["base_cv_mae"])}</b></div>'
            f'<div class="side-note">{metriques["n_train"]} annonces d\'entraînement · '
            f'{metriques["n_test"]} de test · {metriques["n_features"]} variables encodées.</div></div>',
            unsafe_allow_html=True,
        )
        st.caption("Projet Data Science · 2026")
    return page


def render_footer(config: dict) -> None:
    m = config["metrics"]
    st.markdown(
        f'<div class="footer"><span>PC Price AI · Projet Data Science</span>'
        f'<span>XGBoost · MAE {format_dt(m["MAE"])} · R² {format_num(m["R2"], 3)}</span>'
        f'<span>Données Tayara.tn · {date.today().strftime("%d/%m/%Y")}</span></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page Estimation
# ---------------------------------------------------------------------------
def render_estimation(ctx: dict) -> None:
    config = ctx["config"]
    model = ctx["model"]
    preprocessor = ctx["preprocessor"]
    input_columns = ctx["input_columns"]
    metriques = config["metrics"]
    df = load_market(str(DATA_DIR / "dernierversion_ml.csv"))

    render_hero(
        "Estimez le juste prix d'un PC en quelques secondes",
        "Un modèle XGBoost entraîné sur 775 annonces Tayara, avec une fourchette "
        "de confiance et l'explication instantanée des facteurs qui font monter ou baisser le prix.",
        ["⚡ XGBoost", f"🎯 MAE {format_dt(metriques['MAE'])}", f"📈 R² {format_num(metriques['R2'], 3)}", "🔍 Explicable"],
    )

    st.markdown('<div class="section-eyebrow">Profils rapides</div>', unsafe_allow_html=True)
    preset_cols = st.columns(4)
    for col, (nom, values), libelle, icone in zip(
        preset_cols,
        PRESETS.items(),
        ["Bureau", "Gaming", "Pro", "Apple"],
        ["💼", "🎮", "🧑‍💻", "🍎"],
    ):
        with col:
            st.button(
                f"{icone} {libelle}",
                key=f"preset_{nom}",
                on_click=apply_preset,
                args=(values,),
                width="stretch",
            )

    for key, options in (
        ("cpu_generation", GENERATIONS_CPU),
        ("gpu_numero", GPU_NUMEROS),
        ("ecran_pouces", ECRAN_POUCES),
        ("ecran_hz", ECRAN_HZ),
    ):
        align_option(key, options)

    # Synchronisations effectuées au rendu (les callbacks ne sont pas autorises dans un formulaire).
    sync_gamme()
    sync_gpu()
    sync_cpu_family()

    left, right = st.columns([1.2, 0.8], gap="medium")

    with left:
        with st.form("estimation_form", border=False):
            tabs = st.tabs(["💻 PC", "⚙️ Composants", "🏷️ Annonce"])

            with tabs[0]:
                c1, c2 = st.columns(2)
                with c1:
                    st.selectbox(
                        "Type de PC",
                        ["portable", "fixe", "tout_en_un", "inconnu"],
                        format_func=pretty,
                        key="type_pc",
                    )
                    st.selectbox(
                        "Marque",
                        [x["value"] for x in config["categories"]["marque"]],
                        format_func=pretty,
                        key="marque",
                    )
                with c2:
                    options_gamme = gamme_options(st.session_state.get("marque", "inconnu"))
                    if st.session_state.get("gamme") not in options_gamme:
                        st.session_state.gamme = options_gamme[0]
                    st.selectbox(
                        "Gamme",
                        options_gamme,
                        format_func=pretty,
                        key="gamme",
                    )
                    st.selectbox(
                        "État",
                        ["neuf", "comme_neuf", "tres_bon", "bon", "inconnu"],
                        format_func=pretty,
                        key="etat",
                    )

                st.selectbox(
                    "Système d'exploitation",
                    ["windows_11", "windows_10", "windows", "macos", "linux", "inconnu"],
                    format_func=pretty,
                    key="os",
                )

                c3, c4 = st.columns(2)
                with c3:
                    st.selectbox(
                        "Gouvernorat",
                        [x["value"] for x in config["categories"]["location"]],
                        format_func=pretty,
                        key="location",
                    )
                with c4:
                    st.selectbox(
                        "Quartier / zone",
                        [x["value"] for x in config["categories"]["region_groupee"]],
                        format_func=pretty,
                        key="region_groupee",
                        help="Information fine utilisée par le modèle quand elle est connue. "
                             "Sinon, laissez « Autre ».",
                    )

            with tabs[1]:
                c1, c2 = st.columns(2)
                with c1:
                    st.selectbox(
                        "Marque du processeur",
                        ["intel", "amd", "apple", "qualcomm", "inconnu"],
                        format_func=pretty,
                        key="cpu_marque",
                    )
                    st.selectbox(
                        "Famille CPU",
                        [x["value"] for x in config["categories"]["cpu_famille"]],
                        format_func=pretty,
                        key="cpu_famille",
                    )
                    st.selectbox(
                        "Génération CPU",
                        GENERATIONS_CPU,
                        format_func=format_generation,
                        key="cpu_generation",
                        help="Choisissez 0 pour les familles sans génération (Apple M, Core 2 Duo, Pentium…).",
                    )
                with c2:
                    st.selectbox(
                        "RAM (Go)",
                        [2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128],
                        key="ram_go",
                    )
                    st.selectbox(
                        "Série GPU",
                        [x["value"] for x in config["categories"]["gpu_serie"]],
                        format_func=pretty,
                        key="gpu_serie",
                    )
                    st.selectbox(
                        "Modèle GPU",
                        GPU_NUMEROS,
                        format_func=format_gpu,
                        key="gpu_numero",
                        help="Choisissez le modèle le plus proche (3060 pour une RTX 3060, "
                             "1660 pour une GTX 1660). 0 si le GPU est intégré.",
                    )

                st.markdown("##### Stockage")
                c3, c4, c5 = st.columns(3)
                with c3:
                    st.selectbox(
                        "Type",
                        ["ssd", "hdd", "ssd_hdd", "emmc", "inconnu"],
                        format_func=pretty,
                        key="type_stockage",
                    )
                with c4:
                    st.selectbox("Capacité SSD (Go)", [0, 128, 256, 512, 1000, 2000, 4000], key="ssd_go")
                with c5:
                    st.selectbox("Capacité HDD (Go)", [0, 320, 500, 750, 1000, 2000, 4000], key="hdd_go")
                st.caption("Le type de stockage est recalculé automatiquement à partir des capacités saisies.")

                st.markdown("##### Écran")
                c6, c7 = st.columns(2)
                with c6:
                    st.selectbox(
                        "Taille de l'écran",
                        ECRAN_POUCES,
                        format_func=format_ecran,
                        key="ecran_pouces",
                        help="Choisissez « Sans écran » pour une unité centrale vendue seule.",
                    )
                with c7:
                    st.selectbox(
                        "Fréquence de l'écran",
                        ECRAN_HZ,
                        format_func=format_hz,
                        key="ecran_hz",
                    )
                st.checkbox("Écran tactile", key="tactile")
                st.checkbox(
                    "Écran inclus avec l'unité centrale",
                    key="ecran_inclus",
                    help="Ne concerne que les PC fixes ; pour un portable, l'écran est inclus.",
                )

            with tabs[2]:
                c1, c2 = st.columns(2)
                with c1:
                    st.checkbox("Vendeur professionnel", key="vendeur_pro")
                    st.checkbox("Garantie", key="garantie")
                with c2:
                    st.checkbox("Défaut signalé", key="defaut")
                    st.checkbox("Batterie HS", key="batterie_hs")

                st.number_input(
                    "Nombre d'annonces du vendeur",
                    min_value=1,
                    max_value=200,
                    step=1,
                    key="nb_annonces_vendeur",
                )
                st.slider("Ancienneté de l'annonce (jours)", 0, 90, step=1, key="age_jours")

                with st.expander("📝 Texte de l'annonce (optionnel)"):
                    st.text_input(
                        "Titre",
                        key="titre",
                        max_chars=150,
                        placeholder="Ex. PC Gamer RTX 3060 i7 16 Go SSD",
                    )
                    st.text_area(
                        "Description",
                        key="description",
                        height=90,
                        max_chars=2000,
                        placeholder="Décrivez l'état, les accessoires, l'usage…",
                    )
                    st.caption("Ces textes servent à détecter le profil gaming/professionnel et à calculer les longueurs de texte.")

            st.caption("Validez pour recalculer le prix avec les composants sélectionnés.")
            submitted = st.form_submit_button(
                "💰 Estimer le prix",
                type="primary",
                width="stretch",
            )
    inputs = ListingInputs(
        type_pc=st.session_state.type_pc,
        marque=st.session_state.marque,
        gamme=st.session_state.gamme,
        etat=st.session_state.etat,
        cpu_marque=st.session_state.cpu_marque,
        cpu_famille=st.session_state.cpu_famille,
        cpu_generation=st.session_state.cpu_generation,
        ram_go=st.session_state.ram_go,
        type_stockage=st.session_state.type_stockage,
        ssd_go=st.session_state.ssd_go,
        hdd_go=st.session_state.hdd_go,
        gpu_serie=st.session_state.gpu_serie,
        gpu_numero=st.session_state.gpu_numero,
        ecran_pouces=st.session_state.ecran_pouces,
        ecran_hz=st.session_state.ecran_hz,
        tactile=st.session_state.tactile,
        ecran_inclus=st.session_state.get("ecran_inclus", True) if st.session_state.type_pc == "fixe" else None,
        os=st.session_state.os,
        location=st.session_state.location,
        region_groupee=st.session_state.region_groupee,
        garantie=st.session_state.garantie,
        vendeur_pro=st.session_state.vendeur_pro,
        nb_annonces_vendeur=st.session_state.nb_annonces_vendeur,
        defaut=st.session_state.defaut,
        batterie_hs=st.session_state.batterie_hs,
        age_jours=st.session_state.age_jours,
        titre=st.session_state.titre,
        description=st.session_state.description,
    )

    try:
        feature_row = build_feature_row(inputs, config, input_columns)
        prediction, encoded = predict_price(model, preprocessor, feature_row)
        bas, haut = predict_interval(prediction, metriques)
    except Exception as exc:  # pragma: no cover - garde-fou UI
        with right:
            st.error("Impossible de calculer l'estimation.")
            st.exception(exc)
        return

    if submitted:
        st.toast(f"Prix estimé : {format_dt(prediction)}", icon="💰")

    with right:
        st.markdown(
            f'<div class="price-card"><span class="price-pill">Estimation indicative</span>'
            f'<div class="price-eyebrow">Prix estimé</div>'
            f'<div class="price-value">{format_dt(prediction).replace(" DT", "")}<span>DT</span></div>'
            f'<div class="price-range">Fourchette réaliste à 80 % : '
            f"<b>{format_dt(bas)}</b> – <b>{format_dt(haut)}</b></div>"
            f'<div class="price-note">XGBoost · {metriques["n_test"]} annonces de test · '
            f'R² {format_num(metriques["R2"], 3)} · MAE {format_dt(metriques["MAE"])}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="stat-card">'
            f'<div class="stat-row"><span>Erreur moyenne (MAE)</span>'
            f'<b>{format_dt(metriques["MAE"])}</b></div>'
            f'<div class="stat-row"><span>RMSE</span>'
            f'<b>{format_dt(metriques["RMSE"])}</b></div>'
            f'<div class="stat-row"><span>Erreur relative médiane</span>'
            f'<b>{format_pct(metriques["relative_abs_error_median"] * 100)}</b></div>'
            f'<div class="stat-row"><span>Variance expliquée (R²)</span>'
            f'<b>{format_num(metriques["R2"], 3)}</b></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Contexte marché (calculé ici, affiché sous le formulaire)
        sim = find_similar_listings(df, inputs, prediction)

    # Contexte marché, sur toute la largeur
    if sim["total_scope"] >= 3 and not np.isnan(sim["median"]):
        delta = (prediction - sim["median"]) / sim["median"] * 100
        verdict = "au-dessus" if delta >= 0 else "en dessous"
        pill_class = "pill-amber" if delta >= 0 else "pill-green"
        st.markdown(
            f'<div class="insight"><div class="insight-icon">📊</div><div style="flex:1">'
            f'<div class="insight-title">Contexte marché '
            f'<span class="pill {pill_class}">{"+" if delta >= 0 else "−"}{format_pct(abs(delta))}</span></div>'
            f'<div class="insight-text">Prix médian de <b>{sim["total_scope"]}</b> annonces '
            f'comparables : <b>{format_dt(sim["median"])}</b>. Votre estimation est '
            f'<b>{verdict}</b> de cette médiane.</div>'
            f'<div class="insight-sub">{html.escape(sim["scope"])}</div></div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("Pas assez d'annonces comparables pour situer cette estimation.")

    # Explication locale, sur toute la largeur
    st.markdown("#### 🔍 Ce qui influence cette estimation")
    try:
        contributions = local_contributions(model, encoded, config, top_n=9)
        ordre = contributions.sort_values("abs", ascending=False)["label"].tolist()
        bars = alt.Chart(contributions).mark_bar(cornerRadius=4).encode(
            x=alt.X("contribution:Q", title="Contribution au prix (DT)"),
            y=alt.Y("label:N", sort=ordre, title=None,
                    axis=alt.Axis(labelLimit=180)),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Augmente le prix", "Baisse le prix"],
                    range=["#ef4444", "#10b981"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Facteur"),
                alt.Tooltip("contribution:Q", title="Contribution (DT)", format=",.0f"),
            ],
        )
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
            color="#94a3b8", size=1
        ).encode(x="x:Q")
        st.altair_chart(style_chart(bars + zero, 300), width="stretch")
        st.caption("TreeSHAP : rouge = pousse le prix à la hausse, vert = à la baisse. "
                   "Les contributions sont exprimées en dinars.")
        top = contributions.sort_values("abs", ascending=False).head(4)
        chips = "".join(
            f'<div class="driver {"up" if row.contribution >= 0 else "down"}">'
            f'<span>{html.escape(row.label)}</span>'
            f'<b>{row.contribution:+,.0f} DT</b></div>'
            for row in top.itertuples()
        )
        st.markdown(f'<div class="drivers">{chips}</div>', unsafe_allow_html=True)
    except Exception:
        st.caption("Explication locale indisponible ; le classement global des variables "
                   "reste disponible dans la page Modèle.")

    # Annonces comparables, sur toute la largeur
    st.markdown("#### 🏷️ Annonces comparables")
    if len(sim["listings"]):
        table = sim["listings"].copy()
        def raccourcir(texte: str, taille: int = 58) -> str:
            texte = " ".join(str(texte).split())
            return texte if len(texte) <= taille else texte[: taille - 1].rstrip() + "…"

        table["Annonce"] = table["title"].fillna("").map(raccourcir)
        table["Prix"] = table["prix_final"].map(format_dt)
        table["Lien"] = table["link"]
        st.dataframe(
            table[["Annonce", "Prix", "Lien"]],
            hide_index=True,
            width="stretch",
            column_config={
                "Annonce": st.column_config.TextColumn("Annonce", width="large"),
                "Prix": st.column_config.TextColumn("Prix", width="small"),
                "Lien": st.column_config.LinkColumn("Lien", display_text="Voir ↗", width="small"),
            },
        )
        st.caption(
            f"{sim['total_scope']} annonces comparables · {sim['scope']} · "
            f"médiane {format_dt(sim['median'])}"
        )
    else:
        st.caption("Aucune annonce comparable trouvée.")

    # Export
    export = feature_row.T.reset_index()
    export.columns = ["Caractéristique", "Valeur"]
    export = pd.concat(
        [
            export,
            pd.DataFrame(
                [
                    {"Caractéristique": "prix_estime_dt", "Valeur": round(prediction, 2)},
                    {"Caractéristique": "fourchette_basse_dt", "Valeur": round(bas, 2)},
                    {"Caractéristique": "fourchette_haute_dt", "Valeur": round(haut, 2)},
                ]
            ),
        ],
        ignore_index=True,
    )
    st.download_button(
        "⬇️ Télécharger l'estimation (CSV)",
        data=export.to_csv(index=False).encode("utf-8-sig"),
        file_name="estimation_pc_tayara.csv",
        mime="text/csv",
        width="stretch",
    )


# ---------------------------------------------------------------------------
# Page Marché
# ---------------------------------------------------------------------------
def render_market(ctx: dict) -> None:
    config = ctx["config"]
    df = load_market(str(DATA_DIR / "dernierversion_ml.csv"))
    m = config["market"]

    render_hero(
        "Le marché des PC d'occasion en Tunisie",
        "775 annonces Tayara avec prix : distribution, marques, types de PC et tendance "
        "mensuelle. Ces statistiques servent aussi de contexte à chaque estimation.",
        ["🗂️ 775 annonces", "💰 Médiane 1 200 DT", "📍 23 gouvernorats", "📅 Tendance mensuelle"],
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Annonces analysées", f"{m['n_rows']:,}".replace(",", " "), "avec prix valide", "blue")
    with c2:
        render_kpi("Prix médian", format_dt(m["price_median"]), "50 % sous ce prix", "violet")
    with c3:
        render_kpi("Prix moyen", format_dt(m["price_mean"]), "tiré par les PC chers", "amber")
    with c4:
        render_kpi("Amplitude", f"{format_dt(m['price_min'])} – {format_dt(m['price_max'])}", "min – max", "green")

    onglets = st.tabs(["📈 Distribution", "🏷️ Marques", "💻 Types & RAM", "📅 Tendance"])

    with onglets[0]:
        c1, c2 = st.columns([1.55, 1])
        with c1:
            st.markdown('<div class="chart-pair"></div>', unsafe_allow_html=True)
            q99 = float(df["prix_final"].quantile(0.99))
            hist_df = df[df["prix_final"] <= q99]
            bars = alt.Chart(hist_df).mark_bar(
                color="#3b82f6", opacity=0.82, cornerRadiusTopLeft=3, cornerRadiusTopRight=3
            ).encode(
                x=alt.X("prix_final:Q", bin=alt.Bin(maxbins=42), title="Prix (DT)"),
                y=alt.Y("count():Q", title="Nombre d'annonces"),
                tooltip=[alt.Tooltip("count():Q", title="Annonces")],
            )
            rule = alt.Chart(pd.DataFrame({"median": [m["price_median"]]})).mark_rule(
                color="#ef4444", strokeDash=[6, 4], size=2
            ).encode(x="median:Q")
            st.altair_chart(style_chart(bars + rule, 360), width="stretch")
            st.caption(f"Histogramme tronqué au 99ᵉ centile ({format_dt(q99)}) pour rester lisible. "
                       f"Ligne rouge = médiane ({format_dt(m['price_median'])}).")
        with c2:
            st.markdown("#### Lecture rapide")
            q10 = float(df["prix_final"].quantile(0.10))
            q90 = float(df["prix_final"].quantile(0.90))
            st.markdown(
                f'<div class="insight"><div class="insight-icon">💡</div><div>'
                f'<div class="insight-title">Distribution très asymétrique</div>'
                f'<div class="insight-text">La moyenne ({format_dt(m["price_mean"])}) est '
                f'<b>supérieure</b> à la médiane ({format_dt(m["price_median"])}) : quelques PC '
                f'très chers tirent la distribution vers le haut.</div></div></div>',
                unsafe_allow_html=True,
            )
            st.markdown("")
            st.markdown(
                f"- **10 %** des annonces sont sous **{format_dt(q10)}**.\n"
                f"- **50 %** sont sous **{format_dt(m['price_median'])}**.\n"
                f"- **10 %** dépassent **{format_dt(q90)}**.\n"
                f"- Le maximum observé est **{format_dt(m['price_max'])}**."
            )
            st.caption("Les prix extrêmes sont conservés dans l'analyse : ils correspondent à de vraies annonces (stations de travail, PC gaming haut de gamme).")

    with onglets[1]:
        brand = (
            df.groupby("marque", as_index=False)
            .agg(n=("prix_final", "size"), median=("prix_final", "median"))
            .query("n >= 5")
        )
        brand["Marque"] = brand["marque"].map(pretty)
        brand = brand.sort_values("median", ascending=False)
        c1, c2 = st.columns([1.5, 1])
        with c1:
            st.markdown('<div class="chart-pair"></div>', unsafe_allow_html=True)
            bars = alt.Chart(brand).mark_bar(cornerRadius=4).encode(
                x=alt.X("median:Q", title="Prix médian (DT)"),
                y=alt.Y("Marque:N", sort="-x", title=None),
                color=alt.Color("median:Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=[
                    alt.Tooltip("Marque:N", title="Marque"),
                    alt.Tooltip("median:Q", title="Prix médian (DT)", format=",.0f"),
                    alt.Tooltip("n:Q", title="Annonces"),
                ],
            )
            st.altair_chart(style_chart(bars, 380), width="stretch")
            st.caption("Marques avec au moins 5 annonces. Le prix médian est plus robuste que la moyenne.")
        with c2:
            st.markdown("#### Ce que l'on retient")
            top = brand.iloc[0]
            plus_abondante = brand.sort_values("n", ascending=False).iloc[0]
            st.markdown(
                f"- **{top['Marque']}** affiche le prix médian le plus élevé "
                f"({format_dt(top['median'])}, {int(top['n'])} annonces).\n"
                f"- **{plus_abondante['Marque']}** est la marque la plus représentée "
                f"({int(plus_abondante['n'])} annonces, médiane {format_dt(plus_abondante['median'])}).\n"
                "- Les marques « assemblées » et gaming tirent les prix vers le haut.\n"
                "- Les marques d'entrée de gamme restent sous la médiane du marché."
            )

        st.markdown("#### Tableau des marques")
        st.dataframe(
            brand[["Marque", "n", "median"]].rename(
                columns={"n": "Annonces", "median": "Prix médian (DT)"}
            ).round(0),
            hide_index=True,
            width="stretch",
            column_config={
                "Marque": st.column_config.TextColumn("Marque", width="medium"),
                "Annonces": st.column_config.NumberColumn("Annonces", width="small"),
                "Prix médian (DT)": st.column_config.NumberColumn("Prix médian (DT)", width="small"),
            },
        )

    with onglets[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="chart-pair"></div>', unsafe_allow_html=True)
            type_counts = df.groupby("type_pc", as_index=False).size().rename(columns={"size": "n"})
            type_counts["Type"] = type_counts["type_pc"].map(pretty)
            donut = alt.Chart(type_counts).mark_arc(
                innerRadius=78, outerRadius=140, cornerRadius=4
            ).encode(
                theta=alt.Theta("n:Q"),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(range=["#2563eb", "#7c3aed", "#0ea5e9", "#cbd5e1"]),
                    legend=alt.Legend(title=None, orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("Type:N", title="Type"),
                    alt.Tooltip("n:Q", title="Annonces"),
                ],
            )
            st.altair_chart(style_chart(donut, 330), width="stretch")
            st.caption("Répartition des annonces par type de PC.")
        with c2:
            ram_order = [2, 4, 6, 8, 12, 16, 24, 32, 64]
            ram_df = df[df["ram_go"].isin(ram_order)].copy()
            ram_df["RAM"] = ram_df["ram_go"].astype(int).astype(str) + " Go"
            labels = [f"{r} Go" for r in ram_order if (ram_df["ram_go"] == r).any()]
            q95 = float(df["prix_final"].quantile(0.95))
            box = alt.Chart(ram_df).mark_boxplot(
                extent="min-max", size=20, color="#3b82f6"
            ).encode(
                y=alt.Y("RAM:N", sort=labels, title=None,
                        axis=alt.Axis(labelLimit=70)),
                x=alt.X("prix_final:Q", title="Prix (DT)",
                        scale=alt.Scale(domain=[0, q95])),
                tooltip=[alt.Tooltip("RAM:N", title="RAM")],
            )
            st.altair_chart(style_chart(box, 380), width="stretch")
            st.caption("Prix par quantité de RAM (échelle limitée au 95ᵉ centile). "
                       "La RAM joue, mais moins que le GPU ou la gamme.")

    with onglets[3]:
        trend = df.dropna(subset=["date_parsed"]).copy()
        if trend.empty:
            st.info("Les dates de publication ne sont pas disponibles.")
        else:
            trend["Mois"] = (
                trend["date_parsed"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
            )
            monthly = (
                trend.groupby("Mois", as_index=False)
                .agg(median=("prix_final", "median"), n=("prix_final", "size"))
            )
            monthly["Mois_label"] = monthly["Mois"].dt.strftime("%m/%Y")
            mois_labels = monthly.sort_values("Mois")["Mois_label"].tolist()
            c1, c2 = st.columns([1.5, 1])
            with c1:
                st.markdown('<div class="chart-pair"></div>', unsafe_allow_html=True)
                line = alt.Chart(monthly).mark_line(
                    color="#2563eb", strokeWidth=3, point=alt.OverlayMarkDef(color="#2563eb", size=70)
                ).encode(
                    x=alt.X("Mois_label:N", sort=mois_labels, title=None,
                            axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("median:Q", title="Prix médian (DT)", scale=alt.Scale(zero=False)),
                    tooltip=[
                        alt.Tooltip("Mois_label:N", title="Mois"),
                        alt.Tooltip("median:Q", title="Prix médian (DT)", format=",.0f"),
                        alt.Tooltip("n:Q", title="Annonces"),
                    ],
                )
                st.altair_chart(style_chart(line, 340), width="stretch")
                st.caption("Évolution du prix médian des annonces par mois de publication.")
            with c2:
                etats = (
                    df.groupby("etat", as_index=False)
                    .agg(n=("prix_final", "size"), median=("prix_final", "median"))
                )
                etats["État"] = etats["etat"].map(pretty)
                etats = etats.sort_values("median")
                bars = alt.Chart(etats).mark_bar(cornerRadius=4).encode(
                    x=alt.X("median:Q", title="Prix médian (DT)"),
                    y=alt.Y("État:N", sort="x", title=None),
                    color=alt.Color("median:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
                    tooltip=[
                        alt.Tooltip("État:N"),
                        alt.Tooltip("median:Q", format=",.0f"),
                        alt.Tooltip("n:Q", title="Annonces"),
                    ],
                )
                st.altair_chart(style_chart(bars, 340), width="stretch")
                st.caption("Prix médian selon l'état déclaré dans l'annonce.")


# ---------------------------------------------------------------------------
# Page Modèle
# ---------------------------------------------------------------------------
def render_model(ctx: dict) -> None:
    config = ctx["config"]
    m = config["metrics"]
    sel = config["selection"]
    comparison = load_comparison(str(MODELS_DIR / "model_comparison.csv"))

    render_hero(
        "Un modèle, une procédure rigoureuse",
        "XGBoost a été sélectionné par validation croisée sur le train, puis évalué "
        "une seule fois sur un test indépendant. Le test n'a jamais servi à choisir les hyperparamètres.",
        ["🏆 XGBoost", "🧪 CV 5-fold", "🔒 Test indépendant", "📊 169 variables"],
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("MAE test", format_dt(m["MAE"]), "erreur absolue moyenne", "blue")
    with c2:
        render_kpi("RMSE test", format_dt(m["RMSE"]), "pénalise les grosses erreurs", "violet")
    with c3:
        render_kpi("R² test", format_num(m['R2'], 3), "variance expliquée", "green")
    with c4:
        render_kpi("MAE CV 5-fold", format_dt(sel["base_cv_mae"]), f"± {format_num(sel['base_cv_std'])} DT sur le train", "amber")

    onglets = st.tabs(["🏆 Comparaison", "📊 Importance des variables", "🔬 Validation"])

    with onglets[0]:
        comp = comparison.copy().sort_values("MAE").reset_index(drop=True)
        comp["Modèle"] = comp["Modele"]
        comp["Couleur"] = np.where(
            comp["Modèle"].eq("XGBoost"), "XGBoost (retenu)", "Autres modèles"
        )
        bars = alt.Chart(comp).mark_bar(cornerRadius=4).encode(
            x=alt.X("MAE:Q", title="MAE (DT) — plus bas = meilleur"),
            y=alt.Y("Modèle:N", sort="-x", title=None),
            color=alt.Color(
                "Couleur:N",
                scale=alt.Scale(
                    domain=["XGBoost (retenu)", "Autres modèles"],
                    range=["#2563eb", "#cbd5e1"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Modèle:N"),
                alt.Tooltip("MAE:Q", title="MAE (DT)", format=",.1f"),
                alt.Tooltip("RMSE:Q", title="RMSE (DT)", format=",.1f"),
                alt.Tooltip("R2:Q", title="R²", format=".3f"),
            ],
        )
        st.altair_chart(style_chart(bars, 340), width="stretch")
        st.caption("Comparaison des modèles sur le même jeu de test de 155 annonces.")

        table = comp[["Modèle", "MSE", "MAE", "RMSE", "R2"]].copy()
        table.columns = ["Modèle", "MSE", "MAE (DT)", "RMSE (DT)", "R²"]
        # Formatage français : espace fine pour les milliers, virgule décimale.
        for colonne, decimales in (("MSE", 0), ("MAE (DT)", 1), ("RMSE (DT)", 1)):
            table[colonne] = table[colonne].map(
                lambda v, d=decimales: f"{v:,.{d}f}"
                .replace(",", " ")
                .replace(".", ",")
            )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Modèle": st.column_config.TextColumn("Modèle", width="medium"),
                "MSE": st.column_config.TextColumn(
                    "MSE (DT²)", width="small", alignment="right"
                ),
                "MAE (DT)": st.column_config.TextColumn(
                    "MAE (DT)", width="small", alignment="right"
                ),
                "RMSE (DT)": st.column_config.TextColumn(
                    "RMSE (DT)", width="small", alignment="right"
                ),
                "R²": st.column_config.ProgressColumn(
                    "R²", min_value=0, max_value=1, format="%.3f", width="medium"
                ),
            },
        )
        st.caption("MSE et RMSE sont exprimés en DT² et DT. Le R² est sans unité.")

        st.markdown(
            f'<div class="insight"><div class="insight-icon">🧭</div><div>'
            f'<div class="insight-title">Pourquoi XGBoost de base et pas la version améliorée ?</div>'
            f'<div class="insight-text">La version améliorée obtient une meilleure MAE sur le test '
            f'({format_dt(sel["improved_test_mae"])}), mais elle a été <b>écartée</b> : sa MAE de '
            f'validation croisée ({format_num(sel["improved_cv_mae"])} DT) est légèrement supérieure à celle '
            f'de la version de base ({format_num(sel["base_cv_mae"])} DT). Choisir sur le test aurait biaisé '
            f'l\'évaluation finale. La règle appliquée est : <b>{html.escape(sel["rule"])}</b>.</div>'
            f'<div class="insight-sub">Test final : MAE {format_dt(m["MAE"])} · RMSE {format_dt(m["RMSE"])} · R² {format_num(m["R2"], 3)}</div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    with onglets[1]:
        imp = pd.DataFrame(config["importances"][:14])
        bars = alt.Chart(imp).mark_bar(cornerRadius=4).encode(
            x=alt.X("pct:Q", title="Part du gain total (%)"),
            y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
            color=alt.Color("pct:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
            tooltip=[
                alt.Tooltip("label:N", title="Variable"),
                alt.Tooltip("pct:Q", title="Gain (%)", format=".1f"),
            ],
        )
        st.altair_chart(style_chart(bars, 400), width="stretch")
        st.caption("Gain XGBoost regroupé par variable d'origine : les modalités one-hot d'une même "
                   "variable sont additionnées. La famille CPU, la marque CPU et le GPU dominent.")
        top3 = imp.head(3)
        st.markdown(
            f"- **{top3.iloc[0]['label']}** pèse **{format_pct(top3.iloc[0]['pct'])}** du gain total.\n"
            f"- **{top3.iloc[1]['label']}** pèse **{format_pct(top3.iloc[1]['pct'])}**.\n"
            f"- **{top3.iloc[2]['label']}** pèse **{format_pct(top3.iloc[2]['pct'])}**.\n"
            "- Les variables de localisation et la gamme apportent un signal de marché, "
            "mais elles peuvent aussi refléter des effets géographiques propres à l'échantillon."
        )

    with onglets[2]:
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi("Entraînement", f"{m['n_train']} annonces", "80 % des 775 annonces avec prix", "blue")
        with c2:
            render_kpi("Test", f"{m['n_test']} annonces", "20 %, jamais utilisées pour choisir", "violet")
        with c3:
            render_kpi("Validation croisée", "5 folds", f"MAE {format_num(sel['base_cv_mae'])} ± {format_num(sel['base_cv_std'])} DT", "green")

        st.markdown("#### La procédure, étape par étape")
        st.markdown(
            "1. **Split stratifié 80/20** sur 5 tranches de prix : 620 annonces d'entraînement, "
            "155 de test. La stratification garde la même distribution de prix des deux côtés.\n"
            "2. **Prétraitement appris uniquement sur le train** : imputation, standardisation et "
            "one-hot encoding sont ajustés sur `X_train`, puis appliqués à `X_test`.\n"
            "3. **Validation croisée 5-fold sur le train** : chaque candidat est entraîné sur 4 plis "
            "et évalué sur le 5ᵉ. C'est cette MAE qui sert à sélectionner le modèle.\n"
            "4. **Évaluation finale unique sur le test** : le modèle retenu est entraîné sur tout le "
            "train, puis prédit les 155 annonces de test une seule fois.\n"
            "5. **Sauvegarde** du modèle et du préprocesseur pour l'application web."
        )

        st.markdown("#### Comprendre les métriques")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                "**MAE**\n\nMoyenne des erreurs absolues, en dinars. "
                "C'est la métrique de sélection : elle répond à « de combien je me trompe en moyenne ? »."
            )
        with c2:
            st.markdown(
                "**RMSE**\n\nRacine de l'erreur quadratique moyenne. "
                "Elle pénalise davantage les grosses erreurs, utiles pour repérer les annonces atypiques."
            )
        with c3:
            st.markdown(
                "**R²**\n\nPart de la variance du prix expliquée par le modèle. "
                "0,681 signifie que 68,1 % de la variabilité est capturée ; 31,9 % reste inexpliquée."
            )

        st.markdown(
            f'<div class="insight"><div class="insight-icon">⚠️</div><div>'
            f'<div class="insight-title">Limites à garder en tête</div>'
            f'<div class="insight-text">La MAE de {format_dt(m["MAE"])} correspond à une erreur relative '
            f'médiane de {format_pct(m["relative_abs_error_median"] * 100)} sur le test. Une erreur de {format_dt(m["MAE"])} '
            f'n\'a pas le même impact sur un PC à 800 DT que sur un PC à 4 000 DT. Le modèle ne connaît '
            f'ni la négociation finale, ni l\'état exact, ni les accessoires : l\'estimation reste '
            f'indicative et ne remplace pas une expertise.</div></div></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page À propos
# ---------------------------------------------------------------------------
def render_about(ctx: dict) -> None:
    config = ctx["config"]
    m = config["metrics"]

    render_hero(
        "PC Price AI — un projet Data Science de bout en bout",
        "Du scraping Tayara à l'application web : nettoyage, feature engineering, EDA, "
        "modélisation ML/DL, sélection rigoureuse et déploiement.",
        ["🐍 Python", "🤖 scikit-learn", "⚡ XGBoost", "🎨 Streamlit", "📊 Altair"],
    )

    st.markdown(
        '<div class="pipeline">'
        '<div class="step"><div class="step-num">01 · COLLECTE</div><div class="step-title">Scraping Tayara</div>'
        '<div class="step-text">Annonces PC, caractéristiques, prix, localisation et dates.</div></div>'
        '<div class="step"><div class="step-num">02 · NETTOYAGE</div><div class="step-title">Prétraitement</div>'
        '<div class="step-text">Dédoublonnage, normalisation, contrôle des prix, features métier.</div></div>'
        '<div class="step"><div class="step-num">03 · EXPLORATION</div><div class="step-title">EDA</div>'
        '<div class="step-text">Distributions, corrélations, outliers et relations avec le prix.</div></div>'
        '<div class="step"><div class="step-num">04 · MODÉLISATION</div><div class="step-title">ML + DL</div>'
        '<div class="step-text">Régression, Random Forest, boosting, MLP et validation croisée.</div></div>'
        '<div class="step"><div class="step-num">05 · DÉPLOIEMENT</div><div class="step-title">Application</div>'
        '<div class="step-text">Interface Streamlit, prédiction en direct et explication TreeSHAP.</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Le projet en chiffres")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Annonces avec prix", f"{m['n_train'] + m['n_test']}", "après nettoyage", "blue")
    with c2:
        render_kpi("Features encodées", f"{m['n_features']}", "one-hot + numériques", "violet")
    with c3:
        render_kpi("Modèle final", "XGBoost", "400 arbres, depth 4", "green")
    with c4:
        render_kpi("Erreur médiane", format_pct(m['relative_abs_error_median'] * 100), "sur le test", "amber")

    st.markdown("#### Ce que fait l'application")
    st.markdown(
        "- Reconstruit **les 54 features brutes** attendues par le préprocesseur, avec les mêmes "
        "règles que le notebook (stockage, ratio, flags, gaming/pro, âge, textes).\n"
        "- Applique le **préprocesseur sauvegardé** : imputation, standardisation, one-hot encoding.\n"
        "- Prédit le prix avec **XGBoost** et affiche une **fourchette à 80 %** issue des résidus du test.\n"
        "- Explique chaque estimation avec les **contributions TreeSHAP**, en dinars.\n"
        "- Compare l'estimation à des **annonces réelles** du jeu d'entraînement."
    )

    st.markdown("#### Lancer l'application")
    st.code(
        r"""cd "C:\projetscrap\scrap 3"
.venv-ds\Scripts\python.exe -m streamlit run web\app.py""",
        language="powershell",
    )
    st.caption("L'application s'ouvre sur http://localhost:8501. "
               "Le venv du projet contient déjà Streamlit, XGBoost et Altair.")

    st.markdown("#### Stack technique")
    st.markdown(
        "- **Données** : pandas, numpy, openpyxl\n"
        "- **Modélisation** : scikit-learn, XGBoost\n"
        "- **Interface** : Streamlit, Altair\n"
        "- **Artefacts** : joblib (`best_model.pkl`, `preprocessor.pkl`)\n"
        "- **Suivi** : notebook `tayara2.ipynb`, rapports Markdown, figures PNG"
    )

    st.markdown(
        f'<div class="insight" style="margin-top:14px"><div class="insight-icon">🔎</div><div>'
        f'<div class="insight-title">Transparence méthodologique</div>'
        f'<div class="insight-text">Le modèle final a été choisi par validation croisée sur le train '
        f'(MAE {format_num(config["selection"]["base_cv_mae"])} ± {format_num(config["selection"]["base_cv_std"])} DT), '
        f'puis évalué une seule fois sur le test : MAE {format_dt(m["MAE"])}, '
        f'RMSE {format_dt(m["RMSE"])}, R² {format_num(m["R2"], 3)}. Aucune variable de prix '
        f'(`price`, `source_prix`, `prix_corrige_main`, `prix_suspect`) n\'est utilisée comme feature.</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    global CONFIG
    try:
        ctx = load_artifacts()
    except Exception as exc:
        st.error("L'application ne peut pas démarrer : artefacts introuvables ou illisibles.")
        st.exception(exc)
        st.info(
            "Depuis la racine du projet, exécutez le notebook `notebooks/tayara2.ipynb` "
            "(sections 9 à 19) pour générer `data/X_train.csv`, `data/preprocessor.pkl`, "
            "`models/best_model.pkl` et `models/app_config.json`."
        )
        st.stop()

    CONFIG = ctx["config"]
    page = render_sidebar(CONFIG)

    if page == PAGES[0]:
        restore_inputs()
    init_state()
    if page != PAGES[0]:
        snapshot_inputs()

    if page == PAGES[0]:
        render_estimation(ctx)
    elif page == PAGES[1]:
        render_market(ctx)
    elif page == PAGES[2]:
        render_model(ctx)
    else:
        render_about(ctx)

    render_footer(CONFIG)


if __name__ == "__main__":
    main()

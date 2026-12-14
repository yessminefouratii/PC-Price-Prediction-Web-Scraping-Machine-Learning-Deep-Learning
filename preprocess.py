"""Pretraitement complet et ameliore du dataset tayara.tn -> data/clean.csv

Etapes:
1. Chargement + suppression doublons
2. Filtrage des annonces non-PC
3. Nettoyage des textes
4. Extraction amelioree des features (marque, CPU, generation, RAM, stockage,
   type de stockage, ecran, GPU, OS, etat)
5. Gestion des valeurs manquantes
6. Encodage des variables categorielles
7. Normalisation des variables numeriques
8. Feature engineering
9. Sauvegarde + rapport
"""
import re
import os
import unicodedata
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ------------------------------------------------------------------
# 1. Chargement
# ------------------------------------------------------------------
df = pd.read_csv("data/raw.csv")
initial_shape = df.shape
print("Shape initial:", df.shape)
print("Valeurs manquantes initiales:\n", df.isna().sum())

# ------------------------------------------------------------------
# 2. Suppression des doublons
# ------------------------------------------------------------------
df = df.drop_duplicates(subset=["link"]).reset_index(drop=True)
df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
print("Apres suppression doublons:", df.shape)

# ------------------------------------------------------------------
# 3. Filtrage des annonces non-PC
# ------------------------------------------------------------------
# Mots qui disqualifient une annonce, meme si le mot "pc" apparait
ACCESSORY_WORDS = [
    "manette", "chargeur", "convertisseur", "clavier", "souris", "wifi",
    "kinect", "xbox", "playstation", "tablette", "telephone", "smartphone",
    "casque", "ecouteur", "enceinte", "imprimante", "scanner", "cable",
    "adaptateur", "support", "sacoche", "housse", "webcam", "micro",
    "disque dur", "barrette", "carte graphique", "alimentation", "boitier",
    "moniteur", "monitor", "projecteur", "tv", "television", "gps", "drone",
    "switch", "routeur", "baie", "armoire", "logiciel", "rhinoceros",
    "3ds max", "maya", "ram pour", "barette", "ddr", "sodimm",
    "reseau", "cisco", "allied", "d-link", "extreme networks", "procurve",
    "samsung smart", "smart tv", "lot informatique",
    "materiel informatique", "pieces", "piece", "detecteur",
    "camera", "toner", "cartouche", "onduleur",
]
# Indices forts qu'il s'agit d'une machine complete (prioritaires sur "ecran")
MACHINE_WORDS = [
    "pack pc", "pc complet", "pc bureau", "pc de bureau", "pc portable",
    "pc gamer", "unite centrale", "unite ", "unit ", "ordinateur", "tour ",
]
# Ecran vendu seul (ex: "cran hp", "ecran PC acer")
SCREEN_WORDS = ["cran", "ecran", "moniteur", "monitor", "smart tv", "samsung smart"]
# Annonces qui ne sont pas des ventes de machine
NOISE_WORDS = ["panne", "nechri", "detecteur", "bi3 fissa3"]
INCLUDE_WORDS = [
    "pc", "ordinateur", "laptop", "macbook", "matebook", "thinkpad",
    "ideapad", "pavilion", "razer", "dell", "hp", "lenovo", "asus",
    "acer", "msi", "surface", "serveur", "pack pc", "pc bureau",
    "pc portable", "pc gamer", "pc complet",
]

def is_pc(title):
    t = str(title).lower()
    # 0) bruit / annonces qui ne vendent pas de machine
    if any(w in t for w in NOISE_WORDS):
        return False
    # 1) ecran vendu seul (le titre commence par "cran"/"ecran"...)
    if re.match(r"^(cran|ecran|moniteur|monitor)\b", t):
        return False
    # 2) machine complete : on garde meme si "ecran" figure dans le pack
    if any(w in t for w in MACHINE_WORDS):
        return True
    # 3) accessoire evident (manette, chargeur, RAM, reseau...)
    if any(w in t for w in ACCESSORY_WORDS):
        return False
    # 4) ecran seul / marque ou mot PC generique
    if any(w in t for w in SCREEN_WORDS):
        return False
    return any(w in t for w in INCLUDE_WORDS)

df["is_pc"] = df["title"].apply(is_pc)
df_pc = df[df["is_pc"]].copy().reset_index(drop=True)
print("Annonces PC gardees:", df_pc.shape[0], "/", df.shape[0])

# ------------------------------------------------------------------
# 4. Nettoyage des textes
# ------------------------------------------------------------------
def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s)
    s = s.replace("\u202f", " ").replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()

df_pc["title"] = df_pc["title"].apply(clean_text)
df_pc["description"] = df_pc["description"].apply(clean_text)
df_pc["location"] = df_pc["location"].apply(clean_text).replace("", "Inconnu")
df_pc["region"] = df_pc["region"].apply(clean_text).replace("", "Inconnu")

# Texte combine pour l'extraction (sans accents pour fiabiliser les regex)
def strip_accents(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c))

df_pc["full_text"] = (
    df_pc["title"] + " " + df_pc["description"]
).apply(strip_accents).str.lower()

# ------------------------------------------------------------------
# 5. Extraction amelioree des features
# ------------------------------------------------------------------
BRANDS = [
    "hp", "dell", "lenovo", "asus", "acer", "msi", "apple", "macbook",
    "huawei", "razer", "samsung", "toshiba", "sony", "microsoft", "surface",
    "thinkpad", "ideapad", "pavilion", "discovery", "gigabyte", "alienware",
    "chuwi", "bmax", "teclast", "xiao mi", "xiaomi", "honor", "infinix",
]

def extract_brand(text):
    t = text.lower()
    for b in BRANDS:
        # \b evite les faux positifs (ex: "hp" dans "touchpad")
        if re.search(r"\b" + re.escape(b) + r"\b", t):
            return b.capitalize()
    return "Autre"

CPU_PATTERNS = [
    r"i3[-\s]?\d{4,5}\w*", r"i5[-\s]?\d{4,5}\w*",
    r"i7[-\s]?\d{4,5}\w*", r"i9[-\s]?\d{4,5}\w*",
    r"ryzen\s*[3579]\s*\d{4}\w*", r"celeron\s*\w+",
    r"pentium\s*\w+", r"xeon\s*\w+", r"athlon\s*\w+",
    r"m1\s*(?:pro|max|ultra)?", r"m2\s*(?:pro|max|ultra)?",
    r"m3\s*(?:pro|max|ultra)?",
]

def extract_cpu(text):
    t = text.lower()
    for p in CPU_PATTERNS:
        m = re.search(p, t)
        if m:
            return m.group(0).upper()
    return "Inconnu"

def extract_cpu_generation(text):
    t = text.lower()
    # ex: "10em gen", "10eme generation", "3 me gen", "10th gen"
    m = re.search(r"(\d{1,2})\s*(?:eme|em|me|th|nd|rd|e)\s*(?:gen|generation)", t)
    if m:
        return int(m.group(1))
    # ex: i5-10210U -> 10 ; i7-11800H -> 11 ; i9-14900HX -> 14
    m = re.search(r"i[3579][-\s]?(\d{5})\w*", t)
    if m:
        return int(m.group(1)[:2])
    # ex: i5-1135G7 -> 11 ; i5-1240P -> 12 ; i5-3320U -> 3 ; i7-4790S -> 4
    m = re.search(r"i[3579][-\s]?(\d{4})\w*", t)
    if m:
        d = m.group(1)
        return int(d[:2]) if d[:2] in {"10", "11", "12", "13", "14"} else int(d[0])
    # ex: i5-750 -> 1ere generation
    m = re.search(r"i[3579][-\s]?(\d{3})\w*", t)
    if m:
        return 1
    # ex: Ryzen 5 3600 -> 3 (serie)
    m = re.search(r"ryzen\s*[3579]\s*(\d)", t)
    if m:
        return int(m.group(1))
    return np.nan

def extract_ram(text):
    t = text.lower()
    patterns = [
        r"(\d{1,3})\s*(?:go|gb)\s*(?:de\s*)?(?:ram|memoire)",
        r"(?:ram|memoire)\s*(?:de\s*)?(\d{1,3})\s*(?:go|gb)",
        r"(\d{1,3})\s*(?:go|gb)\s*(?:ddr\d?)",
        r"(\d{1,3})\s*(?:go|gb)\b",
    ]
    for p in patterns:
        m = re.search(p, t)
        if m:
            return int(m.group(1))
    return np.nan

def extract_storage(text):
    t = text.lower()
    patterns = [
        r"(\d{2,4})\s*(?:go|gb)\s*(?:ssd|hdd|nvme|emmc)",
        r"(?:ssd|hdd|nvme|emmc)\s*(?:de\s*)?(\d{2,4})\s*(?:go|gb)",
        r"(\d{1,2})\s*(?:to|tb)\s*(?:ssd|hdd)?",
        r"(\d{2,4})\s*(?:go|gb)\b",
    ]
    for p in patterns:
        m = re.search(p, t)
        if m:
            val = int(m.group(1))
            if "to" in m.group(0) or "tb" in m.group(0):
                val *= 1024
            return val
    return np.nan

def extract_storage_type(text):
    t = text.lower()
    if "nvme" in t:
        return "NVMe"
    if "ssd" in t:
        return "SSD"
    if "hdd" in t or "disque dur" in t:
        return "HDD"
    if "emmc" in t:
        return "eMMC"
    return "Inconnu"

def extract_screen(text):
    t = text.lower()
    m = re.search(r"(\d{2}(?:[.,]\d)?)\s*(?:\"|pouces|inch|')", t)
    if m:
        return float(m.group(1).replace(",", "."))
    m = re.search(r"(?:ecran|screen)\s*(?:de\s*)?(\d{2}(?:[.,]\d)?)", t)
    if m:
        return float(m.group(1).replace(",", "."))
    return np.nan

GPU_PATTERNS = [
    r"rtx\s*\d{4}\s*(?:ti|super)?", r"gtx\s*\d{4}\s*(?:ti|super)?",
    r"radeon\s*\w+", r"iris\s*xe", r"intel\s*hd\s*graphics",
    r"geforce\s*\w+", r"quadro\s*\w+", r"rx\s*\d{4}",
]

def extract_gpu(text):
    t = text.lower()
    for p in GPU_PATTERNS:
        m = re.search(p, t)
        if m:
            return m.group(0).upper()
    return "Inconnu"

def extract_os(text):
    t = text.lower()
    if "windows 11" in t:
        return "Windows 11"
    if "windows 10" in t:
        return "Windows 10"
    if "windows" in t:
        return "Windows"
    if "macos" in t or "mac os" in t:
        return "macOS"
    if "linux" in t or "ubuntu" in t:
        return "Linux"
    return "Inconnu"

def extract_condition(text):
    t = text.lower()
    if "neuf" in t or "jamais servi" in t or "sous blister" in t:
        return "Neuf"
    if "comme neuf" in t or "excellent" in t or "impeccable" in t or "10/10" in t:
        return "Comme neuf"
    if "occasion" in t or "utilise" in t:
        return "Occasion"
    return "Non precise"

df_pc["brand"] = df_pc["full_text"].apply(extract_brand)
df_pc["cpu"] = df_pc["full_text"].apply(extract_cpu)
df_pc["cpu_generation"] = df_pc["full_text"].apply(extract_cpu_generation)
df_pc["ram_gb"] = df_pc["full_text"].apply(extract_ram)
df_pc["storage_gb"] = df_pc["full_text"].apply(extract_storage)
df_pc["storage_type"] = df_pc["full_text"].apply(extract_storage_type)
df_pc["screen_inch"] = df_pc["full_text"].apply(extract_screen)
df_pc["gpu"] = df_pc["full_text"].apply(extract_gpu)
df_pc["os"] = df_pc["full_text"].apply(extract_os)
df_pc["condition"] = df_pc["full_text"].apply(extract_condition)

# Validation des plages physiques (evite les confusions RAM/stockage)
df_pc.loc[~df_pc["ram_gb"].between(1, 256), "ram_gb"] = np.nan
df_pc.loc[~df_pc["storage_gb"].between(16, 8192), "storage_gb"] = np.nan
df_pc.loc[~df_pc["screen_inch"].between(10, 20), "screen_inch"] = np.nan
df_pc.loc[~df_pc["cpu_generation"].between(1, 20), "cpu_generation"] = np.nan

# ------------------------------------------------------------------
# 5b. Couverture de l'extraction (avant imputation)
# ------------------------------------------------------------------
coverage = {
    "marque": float((df_pc["brand"] != "Autre").mean() * 100),
    "cpu": float((df_pc["cpu"] != "Inconnu").mean() * 100),
    "generation": float(df_pc["cpu_generation"].notna().mean() * 100),
    "ram": float(df_pc["ram_gb"].notna().mean() * 100),
    "stockage": float(df_pc["storage_gb"].notna().mean() * 100),
    "type_stockage": float((df_pc["storage_type"] != "Inconnu").mean() * 100),
    "ecran": float(df_pc["screen_inch"].notna().mean() * 100),
    "gpu": float((df_pc["gpu"] != "Inconnu").mean() * 100),
    "os": float((df_pc["os"] != "Inconnu").mean() * 100),
    "etat": float((df_pc["condition"] != "Non precise").mean() * 100),
}
print("\nCouverture de l'extraction (avant imputation):")
for k, v in coverage.items():
    print(f"  {k}: {v:.1f}%")

# ------------------------------------------------------------------
# 6. Gestion des valeurs manquantes
# ------------------------------------------------------------------
df_pc["currency"] = df_pc["currency"].fillna("TND").replace("", "TND")

# Traitement des prix aberrants (ex: 4 500 000 TND)
df_pc.loc[(df_pc["price"] < 50) | (df_pc["price"] > 100000), "price"] = np.nan

global_median = df_pc["price"].median()
df_pc["price"] = df_pc["price"].fillna(
    df_pc.groupby("brand")["price"].transform("median")
)
df_pc["price"] = df_pc["price"].fillna(global_median)

for col in ["ram_gb", "storage_gb", "screen_inch", "cpu_generation"]:
    df_pc[col] = df_pc[col].fillna(df_pc[col].median())

df_pc["date"] = pd.to_datetime(df_pc["date"], errors="coerce", utc=True)
df_pc["age_days"] = (pd.Timestamp.now(tz="UTC") - df_pc["date"]).dt.days
df_pc["age_days"] = df_pc["age_days"].fillna(df_pc["age_days"].median())

# ------------------------------------------------------------------
# 7. Feature engineering
# ------------------------------------------------------------------
df_pc["price_per_ram"] = df_pc["price"] / df_pc["ram_gb"].replace(0, np.nan)
df_pc["price_per_storage"] = df_pc["price"] / df_pc["storage_gb"].replace(0, np.nan)
df_pc["ram_storage_ratio"] = df_pc["ram_gb"] / df_pc["storage_gb"].replace(0, np.nan)
df_pc["is_gaming"] = df_pc["full_text"].str.contains("gamer|gaming|rtx|gtx").astype(int)
df_pc["is_pro"] = df_pc["full_text"].str.contains("pro|professionnel|workstation|precision|thinkpad").astype(int)
df_pc["is_apple"] = df_pc["brand"].str.lower().eq("macbook") | df_pc["full_text"].str.contains("macbook|mac os|macos")
df_pc["is_apple"] = df_pc["is_apple"].astype(int)
df_pc["is_ssd"] = df_pc["storage_type"].isin(["SSD", "NVMe"]).astype(int)
df_pc["ram_x_storage"] = df_pc["ram_gb"] * df_pc["storage_gb"]
df_pc["price_log"] = np.log1p(df_pc["price"])

# ------------------------------------------------------------------
# 8. Encodage + normalisation
# ------------------------------------------------------------------
cat_cols = ["brand", "location", "condition", "storage_type", "os", "gpu"]
num_cols = ["ram_gb", "storage_gb", "screen_inch", "cpu_generation", "age_days",
            "price_per_ram", "price_per_storage", "ram_storage_ratio",
            "is_gaming", "is_pro", "is_apple", "is_ssd", "ram_x_storage", "price_log"]

for col in num_cols:
    df_pc[col] = df_pc[col].fillna(df_pc[col].median())

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_cat = encoder.fit_transform(df_pc[cat_cols])

scaler = StandardScaler()
X_num = scaler.fit_transform(df_pc[num_cols])

cat_feature_names = encoder.get_feature_names_out(cat_cols)
X_cat_df = pd.DataFrame(X_cat, columns=cat_feature_names)
X_num_df = pd.DataFrame(X_num, columns=[c + "_scaled" for c in num_cols])

# ------------------------------------------------------------------
# 9. Sauvegarde
# ------------------------------------------------------------------
base_cols = ["title", "description", "price", "currency", "location", "region",
             "date", "link", "brand", "cpu", "storage_type", "gpu", "os", "condition"]
clean = pd.concat([
    df_pc[base_cols],
    df_pc[num_cols],
    X_num_df,
    X_cat_df,
], axis=1)

clean.to_csv("data/clean.csv", index=False, encoding="utf-8")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoder, "models/encoder.pkl")
joblib.dump(num_cols, "models/num_cols.pkl")
joblib.dump(cat_cols, "models/cat_cols.pkl")

# ------------------------------------------------------------------
# 10. Rapport
# ------------------------------------------------------------------
report = []
report.append("# Rapport de pretraitement (ameliore)\n")
report.append(f"- Shape initial: {initial_shape}\n")
report.append(f"- Shape apres nettoyage: {clean.shape}\n")
report.append(f"- Annonces PC gardees: {len(df_pc)}\n")
report.append(f"- Valeurs manquantes apres pretraitement: {int(clean.isna().sum().sum())}\n")
report.append(f"- Prix: min={df_pc['price'].min():.0f}, max={df_pc['price'].max():.0f}, mediane={df_pc['price'].median():.0f}\n")
report.append(f"- RAM (Go): mediane={df_pc['ram_gb'].median():.0f}\n")
report.append(f"- Stockage (Go): mediane={df_pc['storage_gb'].median():.0f}\n")
report.append(f"- Ecran (pouces): mediane={df_pc['screen_inch'].median():.1f}\n")
report.append(f"- Generation CPU: mediane={df_pc['cpu_generation'].median():.0f}\n")
report.append("\n## Couverture de l'extraction (avant imputation)\n")
for k, v in coverage.items():
    report.append(f"- {k}: {v:.1f}%")
report.append("\n")
report.append(f"\n## Marques\n{df_pc['brand'].value_counts().to_string()}\n")
report.append(f"\n## CPU\n{df_pc['cpu'].value_counts().head(15).to_string()}\n")
report.append(f"\n## Type de stockage\n{df_pc['storage_type'].value_counts().to_string()}\n")
report.append(f"\n## OS\n{df_pc['os'].value_counts().to_string()}\n")
report.append(f"\n## Etat\n{df_pc['condition'].value_counts().to_string()}\n")

with open("reports/preprocessing_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\n=== PRETRAITEMENT TERMINE ===")
print("Shape clean:", clean.shape)
print("Valeurs manquantes restantes:", int(clean.isna().sum().sum()))
print("Fichiers: data/clean.csv, models/scaler.pkl, models/encoder.pkl")
print("Rapport: reports/preprocessing_report.md")

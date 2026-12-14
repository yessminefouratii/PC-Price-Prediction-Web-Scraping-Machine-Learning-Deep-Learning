"""Configuration centrale du projet de scraping tayara.tn.

Tous les reglages modifiables sont ici : categories, nombre de pages,
delais, chemins des fichiers, colonnes du CSV, etc.
"""

from pathlib import Path

# ------------------------------------------------------------------
# Chemins du projet
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
RAW_CSV = DATA_DIR / "raw.csv"
LOG_FILE = LOG_DIR / "scraping.log"

# ------------------------------------------------------------------
# Categories a scraper
# Cle = nom court utilise dans les logs / la colonne "category"
# Valeur = URL modele avec {page}
#
# "ordinateurs" est la sous-categorie valide de tayara (environ 1900
# annonces) : elle regroupe portables, fixes, serveurs et pieces.
# Les slugs "ordinateurs-portables" / "ordinateurs-de-bureau" ne sont
# pas reconnus par le site et renvoient le flux general (7800+ annonces
# toutes categories confondues).
# ------------------------------------------------------------------
CATEGORIES = {
    "ordinateurs": (
        "https://www.tayara.tn/listing/c/informatique-et-multimedias/"
        "ordinateurs/?page={page}"
    ),
}

# ------------------------------------------------------------------
# Pagination
# ------------------------------------------------------------------
START_PAGE = 1
MAX_PAGES = 400              # par categorie (le scraper s'arrete avant si pages vides)
STOP_AFTER_EMPTY_PAGES = 3   # s'arrete apres N pages consecutives sans annonce
STOP_AFTER_REPEATED_PAGES = 2  # s'arrete si la pagination renvoie la meme page
MAX_ADS = 0                  # 0 = pas de limite ; sinon nombre max d'annonces scrappees

# ------------------------------------------------------------------
# Navigateur Selenium
# ------------------------------------------------------------------
HEADLESS = True
WINDOW_SIZE = "1400,900"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
PAGE_LOAD_TIMEOUT = 30       # secondes
LISTING_WAIT = 10            # attente max des liens sur une page de liste
ITEM_WAIT = 12               # attente max du contenu d'une fiche
SCROLL_ROUNDS = 4            # nombre de scrolls pour charger les annonces
SCROLL_PAUSE = 1.2           # pause entre deux scrolls (secondes)

# Delais aleatoires pour rester poli avec le site
PAGE_DELAY_MIN = 2.0
PAGE_DELAY_MAX = 4.0
ITEM_DELAY_MIN = 1.0
ITEM_DELAY_MAX = 2.0

# Retentatives en cas d'erreur reseau / timeout
MAX_RETRIES = 3
RETRY_DELAY = 5              # secondes (multiplie par le numero d'essai)

# ------------------------------------------------------------------
# Filtrage des liens
# On garde uniquement les fiches de la categorie "ordinateurs"
# (les pages de liste peuvent contenir des annonces sponsorisees
#  d'autres categories).
# ------------------------------------------------------------------
ITEM_URL_MARKER = "/item/ordinateurs/"
# Liens a ignorer (publicites / bannieres du site)
LINK_EXCLUDE_MARKERS = ("bi3-fissa3", "boost-la-une")

# ------------------------------------------------------------------
# Stockage
# ------------------------------------------------------------------
RESUME = True                # reprendre data/raw.csv s'il existe
SAVE_EVERY_PAGE = True       # sauvegarde incrementale apres chaque page
BACKUP_BEFORE_SAVE = True    # copie raw.csv -> raw.csv.bak avant ecrasement

CSV_COLUMNS = [
    "title",
    "description",
    "price",
    "currency",
    "location",
    "region",
    "date",
    "image",
    "link",
    "category",
    "scraped_at",
]

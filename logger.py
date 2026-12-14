
import logging
import os

# Créer le dossier logs s'il n'existe pas
os.makedirs("logs", exist_ok=True)

# Configuration du logger
logger = logging.getLogger("TayaraScraper")
logger.setLevel(logging.INFO)

# Éviter d'ajouter plusieurs fois les handlers
if not logger.handlers:

    # Format des messages
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Affichage dans le terminal
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Enregistrement dans un fichier
    file_handler = logging.FileHandler(
        "logs/scraper.log",
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

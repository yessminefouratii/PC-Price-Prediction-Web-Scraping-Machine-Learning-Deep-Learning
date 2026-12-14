# Scraping tayara.tn - structure modulaire

## Objectif
Scraper un maximum d'annonces de la sous-categorie **Ordinateurs** de tayara.tn
(portables, fixes, serveurs, pieces) et les enregistrer dans `data/raw.csv`,
avec reprise possible et sauvegarde incrementale.

## Structure du projet

```
scrap 3/
├── config.py        # parametres (categories, pages, delais, chemins, colonnes)
├── logger.py        # logger console + fichier (logs/scraping.log)
├── scraper.py       # Selenium : liste de liens + chargement des fiches
├── extractor.py     # extraction JSON-LD Product -> dictionnaire
├── storage.py       # CSV incremental, dedup par lien, backup
├── main.py          # orchestration CLI
├── data/
│   └── raw.csv      # dataset scrappe
├── logs/
│   └── scraping.log
└── reports/
    └── preprocessing_report.md
```

## Installation

```bash
cd "C:\projetscrap\scrap 3"
C:\projetscrap\.venv\Scripts\python.exe -m pip install -r ..\requirements.txt
```

Google Chrome doit etre installe (Selenium gere le driver automatiquement).

## Lancement

```bash
cd "C:\projetscrap\scrap 3"
C:\projetscrap\.venv\Scripts\python.exe main.py
```

Options utiles :

```bash
python main.py --pages 80            # limiter le nombre de pages
python main.py --max-ads 100          # s'arreter apres 100 nouvelles annonces
python main.py --start-page 10        # reprendre a la page 10
python main.py --no-headless          # voir le navigateur
python main.py --reset                # repartir de zero (l'ancien raw.csv est sauvegarde)
```

## Comment ca fonctionne

1. `main.py` boucle sur les categories et les pages.
2. `scraper.py` charge la page de liste et collecte les liens `/item/ordinateurs/`.
3. `scraper.py` charge chaque fiche et renvoie son HTML.
4. `extractor.py` lit le JSON-LD `Product` et produit un dictionnaire.
5. `storage.py` deduplique par lien et sauvegarde apres chaque page.

## Colonnes produites (data/raw.csv)

`title`, `description`, `price`, `currency`, `location`, `region`,
`date`, `image`, `link`, `category`, `scraped_at`

## Reprise et securite

- Reprend automatiquement `data/raw.csv` s'il existe (`config.RESUME = True`).
- Arret avec `Ctrl+C` : les donnees deja scrapees sont sauvegardees.
- Copie de secours `raw.csv.bak` avant chaque sauvegarde.
- S'arrete si 3 pages consecutives sont vides ou si la pagination se repete.
- ~30 annonces par page, environ 1900 annonces au total pour la sous-categorie Ordinateurs.

## Notes importantes

- Fermer Excel avant de lancer le scraping (sinon le fichier est verrouille).
- Le scraping est long (plusieurs heures pour tout le catalogue) : laissez-le tourner.
- Le pretraitement (`preprocess.py`) est a faire apres, sur le dataset final.

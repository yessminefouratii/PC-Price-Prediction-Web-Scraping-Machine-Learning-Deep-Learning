
import argparse
import sys
from datetime import datetime, timezone

import config

from extractor import parse_item
from logger import logger
from scraper import TayaraScraper
from storage import CSVStorage

from urllib3.exceptions import ReadTimeoutError
from selenium.common.exceptions import WebDriverException


def main():

    # --------------------------------------------------
    # Arguments du programme
    # --------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Scraper Selenium pour les annonces Tayara"
    )

    parser.add_argument(
        "--pages",
        type=int,
        default=None,
        help="Nombre maximum de pages à parcourir"
    )

    parser.add_argument(
        "--start-page",
        type=int,
        default=None,
        help="Page de départ"
    )

    parser.add_argument(
        "--max-ads",
        type=int,
        default=None,
        help="Nombre maximum de nouvelles annonces"
    )

    parser.add_argument(
        "--no-headless",
        action="store_true",
        help="Afficher le navigateur Chrome"
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Réinitialiser le dataset après archivage"
    )

    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Nom de la catégorie à scraper"
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------
    config.HEADLESS = not args.no_headless

    start_page = (
        args.start_page
        if args.start_page is not None
        else config.START_PAGE
    )

    max_pages = (
        args.pages
        if args.pages is not None
        else config.MAX_PAGES
    )

    max_ads = (
        args.max_ads
        if args.max_ads is not None
        else config.MAX_ADS
    )

    # 0 signifie aucune limite
    if max_ads is None:
        max_ads = 0

    # --------------------------------------------------
    # Initialisation du stockage
    # --------------------------------------------------
    storage = CSVStorage(
        path=config.RAW_CSV,
        columns=config.CSV_COLUMNS,
        logger=logger
    )

    # Réinitialisation uniquement si --reset est demandé
    if args.reset:
        storage.reset(backup=True)
        logger.info("Dataset réinitialisé.")

    # Charger les anciennes annonces
    existing_data = storage.load()

    # --------------------------------------------------
    # Affichage des paramètres
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("          TAYARA - SELENIUM SCRAPER")
    print("=" * 60)

    print(f"Fichier CSV             : {config.RAW_CSV}")
    print(f"Annonces existantes     : {existing_data}")
    print(f"Page de départ          : {start_page}")
    print(f"Nombre maximum de pages : {max_pages}")
    print(
        f"Limite nouvelles annonces : "
        f"{max_ads if max_ads > 0 else 'Illimitée'}"
    )
    print(f"Mode Headless           : {config.HEADLESS}")

    print("=" * 60 + "\n")

    # --------------------------------------------------
    # Statistiques
    # --------------------------------------------------
    stats = {
        "pages": 0,
        "new": 0,
        "skipped": 0,
        "errors": 0
    }

    driver_failed = False
    scraper = TayaraScraper(logger=logger)

    # --------------------------------------------------
    # Démarrage du scraping
    # --------------------------------------------------
    try:

        scraper.start()

        # Sélection des catégories
        if args.category:

            if args.category not in config.CATEGORIES:

                logger.error(
                    "Catégorie inconnue : %s",
                    args.category
                )

                return 1

            categories = {
                args.category: config.CATEGORIES[args.category]
            }

        else:
            categories = config.CATEGORIES

        # --------------------------------------------------
        # Parcours des catégories
        # --------------------------------------------------
        for category_name, category_url in categories.items():

            if driver_failed:
                break

            logger.info(
                "Début de la catégorie : %s",
                category_name
            )

            previous_links = set()
            repeated_pages = 0
            empty_pages = 0

            # --------------------------------------------------
            # Parcours des pages
            # --------------------------------------------------
            for page in range(
                start_page,
                start_page + max_pages
            ):

                if driver_failed:
                    break

                # Vérifier la limite d'annonces
                if max_ads > 0 and stats["new"] >= max_ads:

                    logger.info(
                        "Limite de nouvelles annonces atteinte."
                    )

                    break

                logger.info(
                    "Récupération de la page %s : %s",
                    page,
                    category_name
                )

                # Récupération des liens
                try:

                    links = scraper.collect_listing_links(
                        category_url,
                        page
                    )

                except (ReadTimeoutError, WebDriverException):

                    stats["errors"] += 1

                    logger.exception(
                        "ChromeDriver ne répond plus "
                        "pendant la récupération des liens."
                    )

                    driver_failed = True
                    break

                except Exception:

                    stats["errors"] += 1

                    logger.exception(
                        "Erreur pendant la récupération "
                        "de la page %s.",
                        page
                    )

                    continue

                stats["pages"] += 1

                # Vérifier les pages vides
                if not links:

                    empty_pages += 1

                    logger.warning(
                        "Aucun lien trouvé sur la page %s.",
                        page
                    )

                    if empty_pages >= config.STOP_AFTER_EMPTY_PAGES:

                        logger.info(
                            "Nombre maximal de pages vides atteint."
                        )

                        break

                    continue

                empty_pages = 0

                # Détecter les pages répétées
                current_links = set(links)

                if current_links == previous_links:

                    repeated_pages += 1

                    logger.warning(
                        "Page répétée détectée (%s).",
                        repeated_pages
                    )

                    if (
                        repeated_pages
                        >= config.STOP_AFTER_REPEATED_PAGES
                    ):

                        logger.info(
                            "Arrêt : pagination répétée."
                        )

                        break

                    continue

                repeated_pages = 0
                previous_links = current_links

                # --------------------------------------------------
                # Extraction des annonces
                # --------------------------------------------------
                for link in links:

                    if max_ads > 0 and stats["new"] >= max_ads:
                        break

                    # Vérifier les doublons
                    if storage.contains(link):

                        stats["skipped"] += 1
                        continue

                    try:

                        # Ouvrir l'annonce
                        opened = scraper.open_item(link)

                        if not opened:

                            stats["errors"] += 1

                            logger.warning(
                                "Annonce non chargée : %s",
                                link
                            )

                            continue

                        # Extraire les informations
                        row = parse_item(
                            scraper.driver,
                            link
                        )

                    except (ReadTimeoutError, WebDriverException):

                        stats["errors"] += 1

                        logger.exception(
                            "Communication avec ChromeDriver "
                            "interrompue. Arrêt du scraping."
                        )

                        driver_failed = True
                        break

                    except Exception:

                        stats["errors"] += 1

                        logger.exception(
                            "Erreur d'extraction de l'annonce : %s",
                            link
                        )

                        continue

                    # Vérifier le résultat
                    if not row:

                        stats["errors"] += 1

                        logger.warning(
                            "Extraction vide : %s",
                            link
                        )

                        continue

                    # Ajouter la date de collecte
                    row["scraped_at"] = datetime.now(
                        timezone.utc
                    ).isoformat(timespec="seconds")

                    # Ajouter au stockage
                    added = storage.add(row)

                    if added:

                        stats["new"] += 1

                        logger.info(
                            "Nouvelle annonce (%s) : %s | Prix : %s",
                            stats["new"],
                            row.get("title", "Sans titre"),
                            row.get("price", "N/A")
                        )

                # --------------------------------------------------
                # Sauvegarde après chaque page
                # --------------------------------------------------
                if config.SAVE_EVERY_PAGE:

                    storage.save()

                # Arrêt si ChromeDriver ne répond plus
                if driver_failed:
                    break

            if driver_failed:
                break

    except KeyboardInterrupt:

        logger.warning(
            "Interruption manuelle. Sauvegarde des données..."
        )

    except Exception:

        stats["errors"] += 1

        logger.exception(
            "Erreur générale pendant le scraping."
        )

    finally:

        # --------------------------------------------------
        # Sauvegarde finale
        # --------------------------------------------------
        try:

            storage.save(force=True)

            logger.info(
                "Sauvegarde terminée : %s annonces.",
                len(storage.rows)
            )

        except Exception:

            logger.exception(
                "Erreur pendant la sauvegarde finale."
            )

        # --------------------------------------------------
        # Fermeture du navigateur
        # --------------------------------------------------
        try:

            scraper.stop()

        except Exception:

            logger.exception(
                "Erreur pendant la fermeture de Chrome."
            )

    # --------------------------------------------------
    # Résumé final
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("              RÉSUMÉ DU SCRAPING")
    print("=" * 60)

    print(f"Pages parcourues       : {stats['pages']}")
    print(f"Nouvelles annonces     : {stats['new']}")
    print(f"Annonces déjà connues  : {stats['skipped']}")
    print(f"Erreurs                : {stats['errors']}")
    print(f"Total dans le dataset  : {len(storage.rows)}")

    print("=" * 60)

    if driver_failed:

        logger.warning(
            "Scraping arrêté car ChromeDriver ne répondait plus. "
            "Les données ont été sauvegardées. "
            "Tu peux relancer le programme."
        )

    return 1 if driver_failed else 0


if __name__ == "__main__":
    sys.exit(main())

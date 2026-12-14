
"""Scraper Selenium pour tayara.tn.

Deux operations :
1. Collecter les liens des annonces sur une page de liste.
2. Ouvrir une fiche produit avec Selenium.

L'extraction des donnees est effectuee dans extractor.py.
"""

import random
import re
import time
from urllib.parse import urljoin, urlparse, urlunparse

from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

import config


class TayaraScraper:
    """Pilote Chrome et fournit les pages des annonces Tayara."""

    def __init__(self, logger):
        self.log = logger
        self.driver = None

    # ---------------------------------------------------------
    # Cycle de vie
    # ---------------------------------------------------------
    def start(self):
        """Demarre Chrome avec les options de config.py."""

        options = Options()
        options.page_load_strategy = "eager"

        if config.HEADLESS:
            options.add_argument("--headless=new")

        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--disable-notifications")
        options.add_argument("--disable-popup-blocking")
        options.add_argument("--lang=fr-FR")
        options.add_argument(f"--window-size={config.WINDOW_SIZE}")
        options.add_argument(f"user-agent={config.USER_AGENT}")

        self.log.info(
            "Demarrage de Chrome (headless=%s)...",
            "oui" if config.HEADLESS else "non"
        )

        try:
            self.driver = webdriver.Chrome(options=options)
        except Exception as exc:
            raise RuntimeError(
                "Chrome / ChromeDriver introuvable : " + str(exc)
            ) from exc

        self.driver.set_page_load_timeout(config.PAGE_LOAD_TIMEOUT)

        self.log.info("Chrome pret.")

    def stop(self):
        """Ferme proprement le navigateur."""

        if self.driver is not None:
            try:
                self.driver.quit()
                self.log.info("Navigateur ferme.")
            except Exception:
                pass

            self.driver = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    # ---------------------------------------------------------
    # Delais et navigation
    # ---------------------------------------------------------
    def _sleep_page(self):
        time.sleep(
            random.uniform(
                config.PAGE_DELAY_MIN,
                config.PAGE_DELAY_MAX
            )
        )

    def _sleep_item(self):
        time.sleep(
            random.uniform(
                config.ITEM_DELAY_MIN,
                config.ITEM_DELAY_MAX
            )
        )

    def _load(self, url):
        """Charge une URL avec les tentatives configurees."""

        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                self.driver.get(url)
                return True

            except TimeoutException:
                self.log.warning(
                    "Timeout de chargement : %s",
                    url
                )
                return True

            except WebDriverException as exc:
                self.log.warning(
                    "Erreur navigateur (essai %s/%s) : %s",
                    attempt,
                    config.MAX_RETRIES,
                    str(exc).splitlines()[0]
                )

                if attempt < config.MAX_RETRIES:
                    time.sleep(config.RETRY_DELAY * attempt)

        return False

    def _is_blocked(self):
        """Detecte une page de verification ou un CAPTCHA."""

        try:
            title = (self.driver.title or "").lower()
            body = (
                self.driver.find_element(
                    By.TAG_NAME,
                    "body"
                ).text[:2000].lower()
            )

        except Exception:
            return False

        text = title + " " + body

        markers = (
            "captcha",
            "access denied",
            "cf-chl",
            "just a moment"
        )

        return any(marker in text for marker in markers)

    def _normalize_url(self, href):
        """Normalise une URL d'annonce."""

        if not href:
            return ""

        absolute = urljoin(
            "https://www.tayara.tn",
            href
        )

        parsed = urlparse(absolute)

        path = re.sub(
            r"/{2,}",
            "/",
            parsed.path
        )

        return urlunparse(
            (
                "https",
                "www.tayara.tn",
                path,
                "",
                "",
                ""
            )
        )

    # ---------------------------------------------------------
    # Pages de liste
    # ---------------------------------------------------------
    def collect_listing_links(self, url_template, page):
        """Collecte les liens des annonces d'une page."""

        url = url_template.format(page=page)

        self.log.info(
            "Page %s - chargement : %s",
            page,
            url
        )

        if not self._load(url):
            return []

        if self._is_blocked():
            self.log.error(
                "Page %s bloquee par une verification.",
                page
            )
            return []

        try:
            WebDriverWait(
                self.driver,
                config.LISTING_WAIT
            ).until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR, "a[href*='/item/']")
                )
            )

        except TimeoutException:
            self.log.info(
                "Page %s : aucune annonce detectee.",
                page
            )
            return []

        # Chargement progressif du contenu de la page.
        for _ in range(config.SCROLL_ROUNDS):
            try:
                self.driver.execute_script(
                    "window.scrollTo(0, document.body.scrollHeight);"
                )

            except WebDriverException:
                break

            time.sleep(config.SCROLL_PAUSE)

        anchors = self.driver.find_elements(
            By.CSS_SELECTOR,
            "a[href*='/item/']"
        )

        links = []
        seen = set()

        for anchor in anchors:
            try:
                href = anchor.get_attribute("href") or ""

            except WebDriverException:
                continue

            normalized = self._normalize_url(href)

            if not normalized:
                continue

            if config.ITEM_URL_MARKER.lower() not in normalized.lower():
                continue

            if any(
                marker in normalized.lower()
                for marker in config.LINK_EXCLUDE_MARKERS
            ):
                continue

            if normalized in seen:
                continue

            seen.add(normalized)
            links.append(normalized)

        self.log.info(
            "Page %s : %s lien(s) ordinateur(s).",
            page,
            len(links)
        )

        self._sleep_page()

        return links

    # ---------------------------------------------------------
    # Fiches produit
    # ---------------------------------------------------------
    def open_item(self, url):
        """Ouvre une fiche et laisse Selenium positionne dessus."""

        if not self._load(url):
            return False

        if self._is_blocked():
            self.log.error(
                "Fiche bloquee par une verification : %s",
                url
            )
            return False

        try:
            WebDriverWait(
                self.driver,
                config.ITEM_WAIT
            ).until(
                EC.presence_of_element_located(
                    (
                        By.CSS_SELECTOR,
                        "script[type='application/ld+json'], h1"
                    )
                )
            )

        except TimeoutException:
            self.log.warning(
                "Contenu lent ou absent : %s",
                url
            )
            return False

        self._sleep_item()

        return True

"""Scraping tayara.tn - Fiches produits enrichies -> data/raw.csv"""
import json
import re
import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from bs4 import BeautifulSoup

BASE_URL = "https://www.tayara.tn/ads/c/informatique-et-multimedias/ordinateurs-portables/?page={}"
MAX_PAGES = 50
START_PAGE = 18
WAIT_SECONDS = 3

EXCLUDE_WORDS = [
    "manette", "chargeur", "convertisseur", "clavier", "souris", "wifi",
    "kinect", "xbox", "playstation", "tablette", "telephone", "smartphone",
    "casque", "ecouteur", "enceinte", "imprimante", "scanner", "cable",
    "adaptateur", "support", "sacoche", "housse", "webcam", "micro",
    "disque dur", "barrette", "carte graphique", "alimentation", "boitier",
    "ecran", "moniteur", "projecteur", "tv", "television", "gps", "drone",
]
INCLUDE_WORDS = [
    "pc", "ordinateur", "laptop", "macbook", "matebook", "thinkpad",
    "ideapad", "pavilion", "razer", "dell", "hp", "lenovo", "asus",
    "acer", "msi", "surface", "serveur", "pack pc", "pc bureau",
    "pc portable", "pc gamer", "pc complet",
]


def is_pc_title(title):
    t = str(title).lower()
    if any(w in t for w in EXCLUDE_WORDS):
        return False
    return any(w in t for w in INCLUDE_WORDS)


def create_driver():
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
    return webdriver.Chrome(options=opts)


def get_jsonld(driver):
    """Extrait le JSON-LD de type Product depuis la page."""
    soup = BeautifulSoup(driver.page_source, "html.parser")
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string)
        except Exception:
            continue
        if isinstance(data, dict) and data.get("@type") == "Product":
            return data
    return None


def scrape_list_links(driver, page_num):
    """Scrape une page de liste et retourne les liens /item/ filtrees."""
    url = BASE_URL.format(page_num)
    driver.get(url)
    time.sleep(WAIT_SECONDS)
    links = driver.find_elements(By.CSS_SELECTOR, "a[href*='/item/']")
    hrefs = []
    seen = set()
    for link in links:
        href = link.get_attribute("href") or ""
        if "/item/" not in href:
            continue
        title = link.text.strip()
        hl = href.lower()
        # Garder uniquement les vraies annonces PC (titre + URL)
        if not is_pc_title(title):
            continue
        if not ("ordinateur" in hl or "pc" in hl or "laptop" in hl):
            continue
        if href in seen:
            continue
        seen.add(href)
        hrefs.append(href)
    return hrefs


def scrape_fiche(driver, url):
    """Scrape une fiche produit et retourne un dict."""
    driver.get(url)
    time.sleep(2)
    data = get_jsonld(driver)
    if data:
        offers = data.get("offers", {}) or {}
        address = data.get("address", {}) or {}
        return {
            "title": data.get("name", ""),
            "description": data.get("description", ""),
            "price": offers.get("price"),
            "currency": offers.get("priceCurrency", ""),
            "location": address.get("addressLocality", ""),
            "region": address.get("addressRegion", ""),
            "date": data.get("datePublished", ""),
            "image": data.get("image", ""),
            "link": url,
        }
    # Fallback: texte brut
    try:
        text = driver.find_element(By.TAG_NAME, "body").text
    except Exception:
        text = ""
    return {"title": "", "description": text[:500], "price": None, "currency": "", "location": "", "region": "", "date": "", "image": "", "link": url}


def main():
    driver = create_driver()
    # Charger les donnees deja scrapees pour reprendre sans doublons
    try:
        existing = pd.read_csv("data/raw.csv")
        all_rows = existing.to_dict("records")
        seen_links = set(existing["link"].dropna().tolist())
        print(f"Reprise: {len(all_rows)} lignes deja presentes")
    except Exception:
        all_rows = []
        seen_links = set()
    try:
        for page in range(START_PAGE, MAX_PAGES + 1):
            hrefs = scrape_list_links(driver, page)
            print(f"Page {page}: {len(hrefs)} liens PC trouves")
            for href in hrefs:
                if href in seen_links:
                    continue
                seen_links.add(href)
                row = scrape_fiche(driver, href)
                all_rows.append(row)
                safe_title = str(row['title'])[:50].encode('ascii', 'ignore').decode('ascii')
                print(f"  -> {safe_title} | {row['price']} {row['currency']}")
            # Sauvegarde incrementale apres chaque page
            pd.DataFrame(all_rows).to_csv("data/raw.csv", index=False, encoding="utf-8")
            print(f"  [sauvegarde] {len(all_rows)} lignes")
    finally:
        driver.quit()

    df = pd.DataFrame(all_rows)
    df.to_csv("data/raw.csv", index=False, encoding="utf-8")
    print("\n=== RESUME ===")
    print("Shape:", df.shape)
    print("Colonnes:", list(df.columns))
    print("Prix non vides:", int(df["price"].notna().sum()), "/", len(df))
    print("Fichier sauvegarde: data/raw.csv")


if __name__ == "__main__":
    main()

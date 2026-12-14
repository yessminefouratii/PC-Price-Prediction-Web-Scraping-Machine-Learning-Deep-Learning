"""Scraping tayara.tn - Annonces PC portables/ordinateurs -> data/raw.csv"""
import re
import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

BASE_URL = "https://www.tayara.tn/ads/c/informatique-et-multimedias/ordinateurs-portables/?page={}"
MAX_PAGES = 10
WAIT_SECONDS = 5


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


def extract_price(text):
    """Extrait le prix (ex: '1 800 DT') depuis le texte de l'annonce."""
    m = re.search(r"(\d[\d\s]*\d|\d+)\s*DT", text)
    if m:
        return m.group(0).strip()
    return ""


def scrape_page(driver, page_num):
    """Scrape une page et retourne la liste des annonces (dict)."""
    url = BASE_URL.format(page_num)
    driver.get(url)
    time.sleep(WAIT_SECONDS)

    links = driver.find_elements(By.CSS_SELECTOR, "a[href*='/item/']")
    products = []
    seen = set()
    for link in links:
        href = link.get_attribute("href") or ""
        if "/item/" not in href:
            continue
        # Filtrer les annonces d'ordinateurs/PC portables
        href_lower = href.lower()
        text = link.text.strip()
        if not ("ordinateur" in href_lower or "pc" in href_lower or "laptop" in href_lower):
            continue
        if href in seen:
            continue
        seen.add(href)
        price = extract_price(text)
        # Le titre est le texte sans le prix et la localisation
        title = text
        products.append({"title": title, "price": price, "link": href})
    return products, len(links)


def main():
    driver = create_driver()
    all_products = []
    try:
        for page in range(1, MAX_PAGES + 1):
            products, n_links = scrape_page(driver, page)
            all_products.extend(products)
            print(f"Page {page}: {len(products)} annonces PC (liens trouves: {n_links}, total: {len(all_products)})")
            if n_links == 0:
                print("Aucun lien -> arret.")
                break
    finally:
        driver.quit()

    df = pd.DataFrame(all_products)
    # Supprimer les doublons par lien
    df = df.drop_duplicates(subset=["link"]).reset_index(drop=True)
    df.to_csv("data/raw.csv", index=False, encoding="utf-8")

    print("\n=== RESUME ===")
    print("Shape:", df.shape)
    print("Colonnes:", list(df.columns))
    print("Prix non vides:", int(df["price"].notna().sum()) if "price" in df else 0, "/", len(df))
    print("Fichier sauvegarde: data/raw.csv")


if __name__ == "__main__":
    main()

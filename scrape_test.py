"""Test scraping tayara.tn - Ordinateurs Portables."""
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
import time

URL = "https://www.tayara.tn/ads/c/informatique-et-multimedias/ordinateurs-portables/?page=1"

opts = Options()
opts.add_argument("--headless=new")
opts.add_argument("--no-sandbox")
opts.add_argument("--disable-dev-shm-usage")
opts.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

driver = webdriver.Chrome(options=opts)
try:
    driver.get(URL)
    time.sleep(5)
    print("TITLE:", driver.title)
    print("URL:", driver.current_url)
    # Cherche les cartes d'annonces
    cards = driver.find_elements(By.CSS_SELECTOR, "article, .ad-card, .listing, [class*='card'], [class*='ad']")
    print("nb cartes approx:", len(cards))
    if cards:
        print("HTML carte (extrait):\n", cards[0].get_attribute("outerHTML")[:1500])
    with open("data/page_sample.html", "w", encoding="utf-8") as f:
        f.write(driver.page_source)
    print("HTML sauvegarde dans data/page_sample.html")
finally:
    driver.quit()

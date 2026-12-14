"""Test scraping d'une fiche produit tayara.tn."""
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
import time

URL = "https://www.tayara.tn/item/ordinateurs/tunis/tunis/pc-bureau-gamer-ryzen-5-3600-rtx-3050-6g-16-go-ram-ecran-msi-pro-mp225-215/6b057cce28cf9f77de940646/"

opts = Options()
opts.add_argument("--headless=new")
opts.add_argument("--no-sandbox")
opts.add_argument("--disable-dev-shm-usage")
opts.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

driver = webdriver.Chrome(options=opts)
try:
    driver.get(URL)
    time.sleep(5)
    with open("data/fiche_sample.html", "w", encoding="utf-8") as f:
        f.write(driver.page_source)
    print("HTML sauvegarde dans data/fiche_sample.html")
    # Affiche un extrait nettoye
    text = driver.find_element(By.TAG_NAME, "body").text
    clean = text.encode('ascii', 'ignore').decode('ascii')
    print("=== TEXTE (extrait nettoye) ===")
    print(clean[:2000])
finally:
    driver.quit()

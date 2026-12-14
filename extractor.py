
import json
import re
from urllib.parse import urlparse


def clean_text(value):
    """Nettoie une valeur textuelle."""
    if value is None:
        return ""

    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)

    return re.sub(r"\s+", " ", str(value)).strip()


def parse_price(value):
    """Convertit le prix en nombre lorsque c'est possible."""
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return value

    value = str(value).replace("\xa0", " ").strip()
    value = re.sub(r"[^\d.,]", "", value)
    value = value.replace(",", ".")

    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def category_from_url(url):
    """Détermine la catégorie à partir de l'URL."""
    path = urlparse(url).path.lower()

    if "ordinateur" in path or "ordinateur-portable" in path:
        return "Ordinateurs"

    if "informatique" in path:
        return "Informatique"

    return "Non spécifiée"


def find_product(driver):
    """
    Récupère les données JSON-LD de type Product.
    Un seul appel Selenium est effectué pour récupérer les scripts.
    """
    scripts = driver.execute_script("""
        return Array.from(
            document.querySelectorAll('script[type="application/ld+json"]')
        ).map(script => script.textContent);
    """)

    for raw in scripts or []:
        if not raw or not raw.strip():
            continue

        try:
            data = json.loads(raw)

        except (json.JSONDecodeError, TypeError, ValueError):
            continue

        if isinstance(data, list):
            items = data

        elif isinstance(data, dict):
            graph = data.get("@graph", [])
            items = graph if isinstance(graph, list) else [data]

            if not graph:
                items = [data]

        else:
            continue

        for item in items:
            if not isinstance(item, dict):
                continue

            item_type = item.get("@type", [])

            if isinstance(item_type, str):
                item_type = [item_type]

            if "Product" in item_type:
                return item

    return None


def first_offer(product):
    """Récupère la première offre disponible."""
    if not isinstance(product, dict):
        return {}

    offers = product.get("offers", {})

    if isinstance(offers, list):
        return offers[0] if offers and isinstance(offers[0], dict) else {}

    if isinstance(offers, dict):
        return offers

    return {}


def first_image(image):
    """Récupère une seule URL d'image."""
    if isinstance(image, list):
        return clean_text(image[0]) if image else ""

    if isinstance(image, dict):
        return clean_text(image.get("url", ""))

    return clean_text(image)


def parse_item(driver, url):
    """
    Extrait les informations d'une annonce.
    Les informations HTML principales sont récupérées en un seul appel.
    """

    page_data = driver.execute_script("""
        const h1 = document.querySelector('h1');

        const description = document.querySelector(
            'meta[name="description"]'
        );

        return {
            title: h1 ? h1.innerText : '',
            description: description
                ? description.getAttribute('content') || ''
                : ''
        };
    """)

    if not isinstance(page_data, dict):
        page_data = {}

    product = find_product(driver)

    if not isinstance(product, dict):
        product = {}

    offers = first_offer(product)

    address = product.get("address", {})

    if isinstance(address, list):
        address = address[0] if address else {}

    if not isinstance(address, dict):
        address = {}

    title = clean_text(
        product.get("name") or page_data.get("title")
    )

    description = clean_text(
        product.get("description") or page_data.get("description")
    )

    # Ignorer uniquement si aucune information utile n'est trouvée.
    if not title and not description:
        return None

    return {
        "title": title,
        "description": description,
        "price": parse_price(offers.get("price")),
        "currency": clean_text(offers.get("priceCurrency", "")),
        "location": clean_text(address.get("addressLocality", "")),
        "region": clean_text(address.get("addressRegion", "")),
        "date": clean_text(product.get("datePublished", "")),
        "image": first_image(product.get("image", "")),
        "link": url,
        "category": category_from_url(url)
    }

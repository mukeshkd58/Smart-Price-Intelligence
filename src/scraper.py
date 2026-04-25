"""Scraper for books.toscrape.com.

A practice-friendly e-commerce site explicitly designed for scraping.
Collects, per book: title, price, rating, availability count, number of
reviews, category, UPC, description, and source URL.

Usage:
    python scraper.py                       # full scrape (~1000 books)
    python scraper.py --max-pages 2         # smoke test, ~40 books
    python scraper.py --out data/raw.csv    # custom output
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://books.toscrape.com/"
CATALOGUE_URL = urljoin(BASE_URL, "catalogue/")
LISTING_URL_TEMPLATE = urljoin(CATALOGUE_URL, "page-{page}.html")

# The site encodes ratings as CSS classes: "star-rating Three" etc.
RATING_WORDS = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}

logger = logging.getLogger(__name__)


@dataclass
class Book:
    title: str
    price: Optional[float]
    rating: Optional[int]
    availability: Optional[int]
    num_reviews: Optional[int]
    category: Optional[str]
    upc: Optional[str]
    description: Optional[str]
    url: str


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------

def build_session() -> requests.Session:
    """A requests session with retry/backoff and a polite User-Agent."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (compatible; PracticeScraper/1.0; "
            "+educational use on books.toscrape.com)"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    })
    retry = Retry(
        total=4,
        backoff_factor=1.0,                       # 1s, 2s, 4s, 8s
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def fetch(session: requests.Session, url: str, timeout: int = 15) -> Optional[BeautifulSoup]:
    """GET a URL and return parsed soup, or None on failure."""
    try:
        resp = session.get(url, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None
    return BeautifulSoup(resp.content, "html.parser")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_listing_page(soup: BeautifulSoup) -> Iterator[str]:
    """Yield absolute detail-page URLs from one listing page."""
    for article in soup.select("article.product_pod"):
        link = article.select_one("h3 a")
        if link and link.get("href"):
            # Detail links on listing pages are relative to /catalogue/.
            yield urljoin(CATALOGUE_URL, link["href"])


def has_next_page(soup: BeautifulSoup) -> bool:
    return soup.select_one("li.next a") is not None


def _parse_first_number(text: str, cast=float) -> Optional[float]:
    if not text:
        return None
    match = re.search(r"[\d.]+", text)
    return cast(match.group()) if match else None


def parse_detail_page(soup: BeautifulSoup, url: str) -> Optional[Book]:
    title_el = soup.select_one("div.product_main h1")
    if not title_el:
        return None
    title = title_el.get_text(strip=True)

    price_el = soup.select_one("div.product_main p.price_color")
    price = _parse_first_number(price_el.get_text()) if price_el else None

    rating: Optional[int] = None
    rating_el = soup.select_one("div.product_main p.star-rating")
    if rating_el:
        for cls in rating_el.get("class", []):
            if cls in RATING_WORDS:
                rating = RATING_WORDS[cls]
                break

    # The product-info table holds: UPC, availability text, number of reviews, ...
    info: dict[str, str] = {}
    for row in soup.select("table.table-striped tr"):
        th, td = row.find("th"), row.find("td")
        if th and td:
            info[th.get_text(strip=True)] = td.get_text(strip=True)

    availability = _parse_first_number(info.get("Availability", ""), cast=int)
    num_reviews = _parse_first_number(info.get("Number of reviews", ""), cast=int)
    upc = info.get("UPC")

    # Breadcrumb: Home > Books > <Category> > <Title>. Last <a> is the category.
    crumbs = soup.select("ul.breadcrumb li a")
    category = crumbs[-1].get_text(strip=True) if len(crumbs) >= 2 else None

    # Description sits in the <p> directly after #product_description, if any.
    description: Optional[str] = None
    desc_header = soup.select_one("#product_description")
    if desc_header:
        next_p = desc_header.find_next("p")
        if next_p:
            description = next_p.get_text(strip=True)

    return Book(
        title=title,
        price=price,
        rating=rating,
        availability=availability,
        num_reviews=num_reviews,
        category=category,
        upc=upc,
        description=description,
        url=url,
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def scrape(
    max_pages: Optional[int] = None,
    delay: float = 0.5,
    output_path: Path = Path("data/raw_products.csv"),
) -> int:
    """Scrape listing + detail pages, write a CSV. Returns the row count."""
    session = build_session()

    # Phase 1: walk listing pages and collect detail URLs.
    detail_urls: list[str] = []
    page = 1
    while True:
        if max_pages is not None and page > max_pages:
            break
        listing_url = LISTING_URL_TEMPLATE.format(page=page)
        logger.info("Listing page %d: %s", page, listing_url)
        soup = fetch(session, listing_url)
        if soup is None:
            break
        page_urls = list(parse_listing_page(soup))
        if not page_urls:
            break
        detail_urls.extend(page_urls)
        if not has_next_page(soup):
            break
        page += 1
        time.sleep(delay)

    logger.info("Discovered %d product URL(s)", len(detail_urls))

    # Phase 2: fetch each detail page, stream rows to CSV.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[fld.name for fld in fields(Book)])
        writer.writeheader()
        for i, url in enumerate(detail_urls, start=1):
            soup = fetch(session, url)
            if soup is None:
                continue
            book = parse_detail_page(soup, url)
            if book is None:
                logger.warning("Could not parse %s", url)
                continue
            writer.writerow(asdict(book))
            written += 1
            if i % 25 == 0:
                logger.info("Scraped %d / %d", i, len(detail_urls))
            time.sleep(delay)

    logger.info("Done. Wrote %d row(s) to %s", written, output_path)
    return written


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Scrape books.toscrape.com")
    parser.add_argument(
        "--max-pages", type=int, default=None,
        help="Limit listing pages (site has 50). Omit for full scrape.",
    )
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="Seconds between requests (default: 0.5).",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/raw_products.csv"),
        help="Output CSV path (default: data/raw_products.csv).",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        scrape(max_pages=args.max_pages, delay=args.delay, output_path=args.out)
    except KeyboardInterrupt:
        logger.warning("Interrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

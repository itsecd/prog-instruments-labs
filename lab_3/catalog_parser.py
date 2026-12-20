"""Offline HTML e-commerce catalog parser powered by regular expressions.

Extracts structured product rows and store contact metadata from an HTML file
using 10 distinct compiled regular expressions and saves the results to CSV
and JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# 10 compiled regular expressions with named groups, lookarounds, and boundaries.
PRODUCT_CARD_RE = re.compile(
    r'<article\s+class="product-card"[^>]*?data-sku="(?P<raw_sku>[^"]+)"[^>]*>'
    r"(?P<body>.*?)</article>",
    re.DOTALL | re.IGNORECASE,
)
SKU_RE = re.compile(r"\bSKU-(?P<category>[A-Z]{2,4})-(?P<number>\d{4,6})\b")
TITLE_RE = re.compile(
    r'<h2\s+class="title">\s*<a\s+href="(?P<url>/[^"]+)"[^>]*>'
    r"(?P<title>[^<]+)</a>\s*</h2>",
    re.IGNORECASE,
)
PRICE_RE = re.compile(
    r"(?:(?P<prefix_currency>[$€])\s*(?P<prefix_amount>\d[\d\s]*(?:[.,]\d{1,2})?))"
    r"|"
    r"(?:(?P<suffix_amount>\d[\d\s]*(?:[.,]\d{1,2})?)\s*"
    r"(?P<suffix_currency>₽|RUB|USD|EUR|\$|€))",
    re.IGNORECASE,
)
DISCOUNT_RE = re.compile(r"(?<![\d.])-?(?P<percent>[1-9]\d?)%(?!\d)")
RATING_RE = re.compile(
    r"(?P<score>(?:[0-4]\.\d|5\.0))\s*\(\s*(?P<reviews>\d+)\s+отзыв\w*\s*\)",
    re.IGNORECASE,
)
STOCK_RE = re.compile(
    r"(?:В\s+наличии:\s*(?P<count>\d+)\s*шт\.|(?P<out>Нет\s+в\s+наличии))",
    re.IGNORECASE,
)
ISO_DATE_RE = re.compile(
    r"\b(?P<year>20\d{2})-(?P<month>0[1-9]|1[0-2])-(?P<day>0[1-9]|[12]\d|3[01])\b"
)
EMAIL_RE = re.compile(
    r"(?<![\w.@+-])"
    r"(?P<local>[A-Za-z0-9]+(?:[._%+-][A-Za-z0-9]+)*)"
    r"@"
    r"(?P<domain>(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,})"
    r"(?![\w.-])"
)
PHONE_RU_RE = re.compile(
    r"(?<!\d)(?:\+7|8)[\s-]?\(?(?P<code>\d{3})\)?[\s-]?"
    r"(?P<part1>\d{3})[\s-]?(?P<part2>\d{2})[\s-]?(?P<part3>\d{2})(?!\d)"
)

CURRENCY_SYMBOLS: dict[str, str] = {
    "₽": "RUB",
    "RUB": "RUB",
    "$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
}


@dataclass(frozen=True)
class Product:
    """Structured product extracted from an HTML card."""

    sku: str
    category: str
    title: str
    url: str
    price: float
    currency: str
    discount_percent: int
    rating: float | None
    reviews: int
    in_stock: bool
    stock_count: int
    updated_at: str | None


@dataclass(frozen=True)
class CatalogReport:
    """Full parsed result including products, contacts, and skipped items."""

    products: list[Product]
    emails: list[str]
    phones: list[str]
    invalid_skus: list[str]


def parse_price(text: str) -> tuple[float, str] | None:
    """Extract normalized ``(amount, iso_currency)`` from a price snippet."""
    match = PRICE_RE.search(text)
    if not match:
        return None
    raw_amount = match.group("prefix_amount") or match.group("suffix_amount")
    raw_currency = match.group("prefix_currency") or match.group("suffix_currency")
    cleaned = raw_amount.replace(" ", "").replace(",", ".")
    return float(cleaned), CURRENCY_SYMBOLS[raw_currency.upper()]


def parse_discount(card_body: str) -> int:
    """Return discount percentage (1..99) or 0 when absent/invalid."""
    discount_span = re.search(
        r'<span\s+class="discount">(.*?)</span>', card_body, re.IGNORECASE
    )
    if not discount_span:
        return 0
    match = DISCOUNT_RE.fullmatch(discount_span.group(1).strip())
    return int(match.group("percent")) if match else 0


def parse_rating(card_body: str) -> tuple[float | None, int]:
    """Extract ``(score, reviews_count)`` within the valid 0.0..5.0 range."""
    match = RATING_RE.search(card_body)
    if not match:
        return None, 0
    return float(match.group("score")), int(match.group("reviews"))


def parse_stock(card_body: str) -> tuple[bool, int]:
    """Extract stock availability flag and unit count."""
    match = STOCK_RE.search(card_body)
    if not match or match.group("out"):
        return False, 0
    count = int(match.group("count"))
    return count > 0, count


def parse_product_card(raw_sku: str, body: str) -> Product | None:
    """Parse a single product card body into a ``Product`` or return ``None``."""
    sku_match = SKU_RE.fullmatch(raw_sku.strip())
    if not sku_match:
        return None

    title_match = TITLE_RE.search(body)
    price_span = re.search(r'<span\s+class="price">(.*?)</span>', body, re.IGNORECASE)
    if not title_match or not price_span:
        return None

    parsed_price = parse_price(price_span.group(1))
    if parsed_price is None:
        return None

    price, currency = parsed_price
    rating, reviews = parse_rating(body)
    in_stock, stock_count = parse_stock(body)
    date_match = ISO_DATE_RE.search(body)

    return Product(
        sku=sku_match.group(0),
        category=sku_match.group("category"),
        title=title_match.group("title").strip(),
        url=title_match.group("url").strip(),
        price=price,
        currency=currency,
        discount_percent=parse_discount(body),
        rating=rating,
        reviews=reviews,
        in_stock=in_stock,
        stock_count=stock_count,
        updated_at=date_match.group(0) if date_match else None,
    )


def extract_contacts(html: str) -> tuple[list[str], list[str]]:
    """Extract unique valid emails and normalized Russian phone numbers."""
    emails = sorted({match.group(0).lower() for match in EMAIL_RE.finditer(html)})
    phones = sorted(
        {
            f"+7-{m.group('code')}-{m.group('part1')}-"
            f"{m.group('part2')}-{m.group('part3')}"
            for m in PHONE_RU_RE.finditer(html)
        }
    )
    return emails, phones


def parse_catalog_html(html: str) -> CatalogReport:
    """Parse all product cards and contact details from an HTML document."""
    products: list[Product] = []
    invalid_skus: list[str] = []

    for card_match in PRODUCT_CARD_RE.finditer(html):
        raw_sku = card_match.group("raw_sku")
        product = parse_product_card(raw_sku, card_match.group("body"))
        if product is None:
            invalid_skus.append(raw_sku)
        else:
            products.append(product)

    emails, phones = extract_contacts(html)
    return CatalogReport(products=products, emails=emails, phones=phones, invalid_skus=invalid_skus)


def write_products_csv(products: list[Product], output_path: Path) -> None:
    """Write extracted products to a UTF-8 CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(products[0]).keys()) if products else list(Product.__annotations__.keys())
    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for product in products:
            writer.writerow(asdict(product))


def write_summary_json(report: CatalogReport, output_path: Path) -> None:
    """Write a JSON summary with counts, contacts, and invalid SKUs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "valid_products": len(report.products),
        "in_stock_products": sum(1 for item in report.products if item.in_stock),
        "invalid_skus": report.invalid_skus,
        "emails": report.emails,
        "phones": report.phones,
    }
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    default_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Parse an HTML product catalog using regular expressions."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_dir / "data" / "catalog.html",
        help="Path to the input HTML catalog.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=default_dir / "output" / "products.csv",
        help="Destination path for the CSV table.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=default_dir / "output" / "summary.json",
        help="Destination path for the JSON summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)
    html = args.input.read_text(encoding="utf-8")
    report = parse_catalog_html(html)
    write_products_csv(report.products, args.csv)
    write_summary_json(report, args.json)
    print(
        f"Parsed {len(report.products)} valid products "
        f"({len(report.invalid_skus)} skipped), "
        f"{len(report.emails)} emails, {len(report.phones)} phones."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

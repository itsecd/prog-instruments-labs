"""Unit tests for the HTML catalog regex parser (Lab 3)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from catalog_parser import (
    DISCOUNT_RE,
    EMAIL_RE,
    ISO_DATE_RE,
    PHONE_RU_RE,
    RATING_RE,
    SKU_RE,
    STOCK_RE,
    extract_contacts,
    main,
    parse_catalog_html,
    parse_price,
)

SAMPLE_HTML = Path(__file__).resolve().parent.parent / "data" / "catalog.html"


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        ("SKU-LAP-10421", True),
        ("SKU-KEY-4012", True),
        ("SKU-BAD-12", False),
        ("sku-lap-10421", False),
        ("SKU-TOOLONG-12345", False),
    ],
)
def test_sku_regex(value: str, valid: bool) -> None:
    assert (SKU_RE.fullmatch(value) is not None) is valid


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("124 990 ₽", (124990.0, "RUB")),
        ("79 490.50 RUB", (79490.5, "RUB")),
        ("$299.99", (299.99, "USD")),
        ("449.00 €", (449.0, "EUR")),
        ("free", None),
    ],
)
def test_price_regex(raw: str, expected: tuple[float, str] | None) -> None:
    assert parse_price(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("-12%", "12"), ("5%", "5"), ("-150%", None), ("0%", None)],
)
def test_discount_regex(raw: str, expected: str | None) -> None:
    match = DISCOUNT_RE.fullmatch(raw)
    assert (match.group("percent") if match else None) == expected


@pytest.mark.parametrize(
    ("raw", "valid"),
    [
        ("4.9 (128 отзывов)", True),
        ("5.0 (1 отзыв)", True),
        ("6.4 (2 отзыва)", False),
    ],
)
def test_rating_regex(raw: str, valid: bool) -> None:
    assert (RATING_RE.search(raw) is not None) is valid


@pytest.mark.parametrize(
    ("raw", "expected_count"),
    [("В наличии: 7 шт.", "7"), ("Нет в наличии", None)],
)
def test_stock_regex(raw: str, expected_count: str | None) -> None:
    match = STOCK_RE.search(raw)
    assert match is not None
    assert match.group("count") == expected_count


@pytest.mark.parametrize(
    ("raw", "valid"),
    [
        ("2026-12-01", True),
        ("2026-01-31", True),
        ("2026-13-40", False),
        ("2026-00-10", False),
        ("2026-05-32", False),
    ],
)
def test_iso_date_regex(raw: str, valid: bool) -> None:
    assert (ISO_DATE_RE.fullmatch(raw) is not None) is valid


def test_contacts_extraction_filters_invalid_entries() -> None:
    text = (
        "ok: a@test.ru, support.team@sub.domain.com; "
        "bad: bad@@email..com, no-domain@; "
        "phones: +7 (495) 123-45-67, 8 (800) 200-30-40, +1 234 567"
    )
    emails, phones = extract_contacts(text)
    assert emails == ["a@test.ru", "support.team@sub.domain.com"]
    assert phones == ["+7-495-123-45-67", "+7-800-200-30-40"]
    assert EMAIL_RE.search("bad@@email..com") is None
    assert PHONE_RU_RE.search("+1 234 567") is None


def test_end_to_end_cli_writes_csv_and_json(tmp_path: Path) -> None:
    csv_path = tmp_path / "products.csv"
    json_path = tmp_path / "summary.json"
    exit_code = main(
        ["--input", str(SAMPLE_HTML), "--csv", str(csv_path), "--json", str(json_path)]
    )
    assert exit_code == 0

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 7
    assert rows[0]["sku"] == "SKU-LAP-10421"
    assert rows[0]["currency"] == "RUB"
    assert rows[0]["discount_percent"] == "12"

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["valid_products"] == 7
    assert summary["in_stock_products"] == 6
    assert summary["invalid_skus"] == ["SKU-BAD-12"]
    assert len(summary["emails"]) == 2
    assert len(summary["phones"]) == 3


def test_parse_catalog_html_rejects_bad_card_sku() -> None:
    report = parse_catalog_html(SAMPLE_HTML.read_text(encoding="utf-8"))
    assert report.invalid_skus == ["SKU-BAD-12"]
    assert any(p.title == "SSD NVMe Rapid 2TB" and p.rating == 5.0 for p in report.products)

"""Extract and validate product cards."""

import logging
from decimal import Decimal
from html import unescape

from .patterns import CARD, FIELD_SPECS, SPACE, TAG


logger = logging.getLogger(__name__)


class InvalidCard(ValueError):
    """A card contains a missing, repeated or invalid field."""


def clean_text(value: str) -> str:
    """Remove inline tags, decode HTML entities and normalize whitespace."""
    return SPACE.sub(" ", unescape(TAG.sub("", value))).strip()


def extract_fields(body: str) -> dict[str, str]:
    """Extract and validate the fields of a single card in schema order."""
    values: dict[str, str] = {}
    for spec in FIELD_SPECS:
        matches = spec.extractor.findall(body)
        if len(matches) != 1:
            raise InvalidCard(f"поле {spec.name} отсутствует или повторяется")
        value = clean_text(matches[0])
        if spec.validator.fullmatch(value) is None:
            raise InvalidCard(f"неверное поле {spec.name}: {value!r}")
        values[spec.name] = value
    return values


def normalize_price(value: str) -> str:
    """Convert a validated price to decimal rubles for CSV export."""
    price = Decimal(value.replace("₽", "").replace(" ", "").replace(",", "."))
    return f"{price:.2f}"


def build_row(values: dict[str, str]) -> dict[str, str]:
    """Transform validated fields into a row of the output table."""
    return {
        "name": values["name"],
        "sku": values["sku"],
        "price_rub": normalize_price(values["price"]),
        "availability": values["availability"].capitalize(),
    }


def parse_catalog(source: str) -> tuple[list[dict[str, str]], list[str]]:
    """Return valid rows and diagnostics for rejected product cards."""
    logger.info("parse.started")
    rows: list[dict[str, str]] = []
    errors: list[str] = []
    seen: set[str] = set()
    for number, card in enumerate(CARD.finditer(source), 1):
        try:
            values = extract_fields(card.group("body"))
        except InvalidCard as error:
            logger.warning("card.invalid number=%d reason=%r", number, str(error))
            errors.append(f"Карточка {number}: {error}")
            continue
        sku = values["sku"]
        if sku in seen:
            logger.warning("card.duplicate number=%d sku=%s", number, sku)
            errors.append(f"Карточка {number}: повтор артикула {sku}")
            continue
        rows.append(build_row(values))
        seen.add(sku)
        logger.debug("card.accepted number=%d sku=%s", number, sku)
    if not rows and not errors:
        logger.warning("parse.empty")
        errors.append("Карточки товаров не найдены")
    logger.info("parse.finished accepted=%d diagnostics=%d", len(rows), len(errors))
    return rows, errors

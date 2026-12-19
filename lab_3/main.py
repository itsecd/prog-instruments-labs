import argparse
from collections.abc import Iterable, Iterator
import csv
from dataclasses import asdict, dataclass, fields
import html
from pathlib import Path
import re
import sys

import requests

from patterns import (
    CARD_PATTERN,
    PLATFORMS_PATTERN,
    PRICE_VALUE_PATTERN,
    SINGLE_FIELD_PATTERNS,
)

BASE_DIR = Path(__file__).resolve().parent
STEAM_SEARCH_URL = "https://store.steampowered.com/search/"
STEAM_PARAMS = {"filter": "topsellers", "l": "russian", "cc": "ru"}
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9",
}


@dataclass(frozen=True)
class SteamGame:
    """Структурированная запись об одной карточке из выдачи Steam."""

    item_id: int
    entity_type: str
    title: str
    url: str
    release_date: str | None
    platforms: str
    discount_pct: int
    original_price: float | None
    final_price: float | None
    currency: str | None
    review_verdict: str | None
    positive_pct: int | None
    reviews_count: int | None


def load_or_fetch_html(cache_path: Path, *, refresh: bool = False) -> str:
    """Читает локальный HTML или скачивает свежую RU-страницу Steam."""
    if cache_path.exists() and not refresh:
        return cache_path.read_text(encoding="utf-8")

    response = requests.get(
        STEAM_SEARCH_URL,
        params=STEAM_PARAMS,
        headers=HEADERS,
        timeout=15.0,
    )
    response.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(response.text, encoding="utf-8")
    return response.text


def _clean_amount(raw_amount: str) -> float:
    """Приводит строку цены с пробелами и запятыми к float."""
    cleaned = raw_amount.replace(" ", "").replace("\u00a0", "")
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(",", "")
    elif re.search(r",\d{2}$", cleaned):
        cleaned = cleaned.replace(",", ".")
    else:
        cleaned = cleaned.replace(",", "")
    return float(cleaned)


def _normalize_currency(raw_currency: str | None) -> str | None:
    """Приводит обозначения рубля (включая латинскую 'p') к коду RUB."""
    if not raw_currency:
        return None
    normalized = raw_currency.lower().rstrip(".")
    if normalized in {"руб", "pуб", "₽", "rub"}:
        return "RUB"
    return raw_currency


def parse_price(raw_price: str | None) -> tuple[float | None, str | None]:
    """Преобразует строку цены в пару (число, валюта)."""
    if not raw_price:
        return None, None

    match = PRICE_VALUE_PATTERN.search(raw_price.strip())
    if not match:
        return None, None
    if match.group("is_free"):
        return 0.0, "FREE"

    amount = _clean_amount(match.group("amount"))
    raw_currency = (
        match.group("currency_prefix") or match.group("currency_suffix")
    )
    return amount, _normalize_currency(raw_currency)


def parse_card(card_html: str) -> SteamGame | None:
    """Извлекает поля из HTML-блока одной карточки и собирает SteamGame."""
    raw: dict[str, str] = {}
    for pattern in SINGLE_FIELD_PATTERNS:
        if match := pattern.search(card_html):
            raw.update(
                {k: v for k, v in match.groupdict().items() if v is not None}
            )

    if "item_id" not in raw or "title" not in raw:
        return None

    final_price, currency = parse_price(raw.get("final_price_raw"))
    original_price, orig_currency = parse_price(raw.get("original_price_raw"))
    if original_price is None and final_price is not None:
        original_price = final_price

    platforms = sorted(set(PLATFORMS_PATTERN.findall(card_html)))
    reviews_raw = raw.get("reviews_count")
    positive_raw = raw.get("positive_pct")

    return SteamGame(
        item_id=int(raw["item_id"]),
        entity_type=raw["entity_type"],
        title=html.unescape(raw["title"].strip()),
        url=raw["url"],
        release_date=raw.get("release_date") or None,
        platforms=", ".join(platforms),
        discount_pct=int(raw.get("discount_pct", 0)),
        original_price=original_price,
        final_price=final_price,
        currency=currency or orig_currency,
        review_verdict=raw.get("review_verdict"),
        positive_pct=int(positive_raw) if positive_raw else None,
        reviews_count=(
            int(re.sub(r"[, \u00a0]", "", reviews_raw))
            if reviews_raw
            else None
        ),
    )


def parse_page(page_html: str) -> Iterator[SteamGame]:
    """Итеративно парсит все карточки со страницы поиска Steam."""
    for card_match in CARD_PATTERN.finditer(page_html):
        if game := parse_card(card_match.group(0)):
            yield game


def export_to_csv(games: Iterable[SteamGame], output_path: Path) -> int:
    """Сохраняет список игр в CSV и возвращает число записанных строк."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [field.name for field in fields(SteamGame)]

    count = 0
    with output_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for game in games:
            writer.writerow(asdict(game))
            count += 1

    return count


def main() -> int:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(
        description="Парсер выдачи Steam на регулярных выражениях.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Скачать свежую RU-страницу со Steam и обновить sample.html.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "steam_games.csv",
        help="Путь к итоговому CSV-файлу.",
    )
    args = parser.parse_args()

    try:
        page_html = load_or_fetch_html(
            BASE_DIR / "sample.html",
            refresh=args.refresh,
        )
    except (requests.RequestException, OSError) as exc:
        print(f"Ошибка загрузки HTML: {exc}", file=sys.stderr)
        return 1

    count = export_to_csv(parse_page(page_html), args.output)
    print(f"Сохранено игр: {count} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

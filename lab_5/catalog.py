import csv
import logging
import re
from dataclasses import asdict, dataclass, fields
from html.parser import HTMLParser
from logging.handlers import RotatingFileHandler
from pathlib import Path

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
SKU = re.compile(r"[A-Z]{2,4}-[0-9]{4}")
PRICE = re.compile(
    r"(?P<rub>[1-9][0-9]{0,2}(?: [0-9]{3})+|[1-9][0-9]*)"
    r"(?:[,.](?P<kop>[0-9]{2}))? *(?:₽|руб\.?)"
)
WEIGHT = re.compile(r"(?P<grams>[1-9][0-9]{0,2}(?:[.,][0-9])?) *г", re.IGNORECASE)
DPI = re.compile(
    r"(?P<dpi>[1-9][0-9]{0,2}(?: [0-9]{3})+|[1-9][0-9]*) *dpi", re.IGNORECASE
)
STOCK = re.compile(r"(?:(?P<count>[1-9][0-9]*) *шт\.?|нет в наличии)", re.IGNORECASE)


@dataclass
class Mouse:
    sku: str
    name: str
    price_rub: str
    weight_g: str
    dpi: int
    stock: int


class CatalogParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.cards: list[tuple[str, str]] = []
        self.sku: str | None = None
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "article":
            self.sku = dict(attrs).get("data-sku") or ""
            self.parts = []

    def handle_data(self, data: str) -> None:
        if self.sku is not None:
            self.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "article" and self.sku is not None:
            text = " ".join(" ".join(self.parts).split())
            self.cards.append((self.sku, text))
            self.sku = None


def parse_card(sku: str, text: str) -> Mouse:
    if not SKU.fullmatch(sku):
        raise ValueError("неверный артикул")
    columns = [part.strip() for part in text.split("|")]
    if len(columns) != 5 or not columns[0]:
        raise ValueError("ожидается название и четыре характеристики")
    name, price, weight, resolution, stock = columns
    if not (money := PRICE.fullmatch(price)):
        raise ValueError("неверная цена")
    if not (mass := WEIGHT.fullmatch(weight)):
        raise ValueError("неверный вес")
    if not (sensor := DPI.fullmatch(resolution)):
        raise ValueError("неверное разрешение")
    if not (available := STOCK.fullmatch(stock)):
        raise ValueError("неверный остаток")
    rubles = money["rub"].replace(" ", "")
    return Mouse(
        sku,
        name,
        f"{rubles}.{money['kop'] or '00'}",
        mass["grams"].replace(",", "."),
        int(sensor["dpi"].replace(" ", "")),
        int(available["count"] or 0),
    )


def export_catalog(source: Path, target: Path) -> tuple[int, int]:
    logger.info("Чтение каталога %s", source.name)
    parser = CatalogParser()
    parser.feed(source.read_text(encoding="utf-8-sig"))
    parser.close()
    logger.info("Найдено карточек: %d", len(parser.cards))
    seen: set[str] = set()
    logger.info("Создание CSV: %s", target.name)
    with target.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, [f.name for f in fields(Mouse)], delimiter=";")
        writer.writeheader()
        for sku, text in parser.cards:
            try:
                mouse = parse_card(sku, text)
                if sku in seen:
                    raise ValueError("повтор артикула")
            except ValueError as error:
                logger.warning("Пропуск %r: %s", sku, error)
                continue
            writer.writerow(asdict(mouse))
            seen.add(sku)
            logger.debug("Записан товар %s, остаток: %d", sku, mouse.stock)
    return len(seen), len(parser.cards) - len(seen)


def configure_logging(log_file: Path) -> None:
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logging.basicConfig(
        level=logging.DEBUG, handlers=[console, file_handler], force=True
    )


def main(source: Path, target: Path) -> int:
    logger.info("Начало обработки каталога")
    try:
        saved, skipped = export_catalog(source, target)
    except (OSError, UnicodeError, csv.Error):
        logger.exception("Ошибка обработки каталога %s", source.name)
        return 1
    logger.info("Записано в %s: %d. Пропущено: %d.", target.name, saved, skipped)
    return 0


if __name__ == "__main__":
    configure_logging(ROOT / "catalog.log")
    raise SystemExit(main(ROOT / "catalog.html", ROOT / "mice.csv"))

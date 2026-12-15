"""CSV export for validated product records."""

import csv
import logging
from pathlib import Path


logger = logging.getLogger(__name__)


COLUMNS = ("name", "sku", "price_rub", "availability")


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    logger.debug("csv.started path=%r rows=%d", str(path), len(rows))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("csv.written path=%r rows=%d", str(path), len(rows))

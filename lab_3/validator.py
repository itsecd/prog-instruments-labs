"""Validate the personal CSV variant used in laboratory work 3."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from checksum import calculate_checksum

FIELD_PATTERNS: Final[Mapping[str, re.Pattern[str]]] = {
    "email": re.compile(r"[A-Za-z0-9.]+@[A-Za-z0-9.]+\.[A-Za-z]{2,}"),
    "height": re.compile(r"\d\.\d{2}"),
    "inn": re.compile(r"\d{12}"),
    "passport": re.compile(r"\d{2} \d{2} \d{6}"),
    "occupation": re.compile(r"[A-Za-zА-Яа-яЁё]+(?:[- ][A-Za-zА-Яа-яЁё]+)*"),
    "latitude": re.compile(r"-?(?:90(?:\.0{1,6})?|[0-8]?\d(?:\.\d{1,6})?)"),
    "hex_color": re.compile(r"#[0-9A-Fa-f]{6}"),
    "issn": re.compile(r"\d{4}-\d{3}[\dXx]"),
    "uuid": re.compile(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-"
        r"[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}"
    ),
    "time": re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}"),
}


def validate_csv(path: Path) -> tuple[list[int], dict[str, int]]:
    """Return zero-based invalid row numbers and invalid counts per field."""
    import csv

    invalid_rows: list[int] = []
    invalid_by_field = {field: 0 for field in FIELD_PATTERNS}

    with path.open(encoding="utf-16", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")
        if reader.fieldnames is None:
            raise ValueError("В CSV отсутствует строка заголовков")
        if set(reader.fieldnames) != set(FIELD_PATTERNS):
            raise ValueError("Заголовки CSV не совпадают со схемой варианта 31")

        for row_number, row in enumerate(reader):
            row_is_invalid = False
            for field, pattern in FIELD_PATTERNS.items():
                value = row.get(field)
                if value is None or pattern.fullmatch(value) is None:
                    invalid_by_field[field] += 1
                    row_is_invalid = True
            if row_is_invalid:
                invalid_rows.append(row_number)

    return invalid_rows, invalid_by_field


def main() -> None:
    """Print validation counts and the checksum expected by the course action."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Путь к файлу варианта 31")
    args = parser.parse_args()

    invalid_rows, invalid_by_field = validate_csv(args.csv_path)
    checksum = calculate_checksum(invalid_rows)
    print(json.dumps(invalid_by_field, ensure_ascii=False, indent=2))
    print(f"Невалидных строк: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()

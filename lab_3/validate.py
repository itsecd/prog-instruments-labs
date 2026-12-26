"""Проверка данных варианта 44."""

import csv
import re
from datetime import date
from pathlib import Path

from checksum import calculate_checksum, serialize_result

VARIANT = 44
WORD = r"[А-Яа-яЁёA-Za-z]+"
PATTERNS = {
    "telephone": re.compile(r"\+7-\([0-9]{3}\)-[0-9]{3}-[0-9]{2}-[0-9]{2}"),
    "height": re.compile(r"[0-9]\.[0-9]{2}"),
    "snils": re.compile(r"[0-9]{11}"),
    "identifier": re.compile(r"[0-9]{2}-[0-9]{2}/[0-9]{2}"),
    "occupation": re.compile(rf"{WORD}(?:[ -]{WORD})*"),
    "longitude": re.compile(
        r"-?(?:(?:[0-9]|[1-9][0-9]|1[0-7][0-9])(?:\.[0-9]+)?"
        r"|180(?:\.0+)?)"
    ),
    "blood_type": re.compile(r"(?:AB|A|B|O)[+\u2212]"),
    "issn": re.compile(r"[0-9]{4}-[0-9]{4}"),
    "locale_code": re.compile(r"[a-z]{2}(?:-[a-z]{2})?"),
    "date": re.compile(
        r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
    ),
}


def valid_row(row: dict) -> bool:
    """Проверяет форматы полей и существование календарной даты."""
    if None in row or not all(
        pattern.fullmatch(row[field] or "") for field, pattern in PATTERNS.items()
    ):
        return False

    try:
        date.fromisoformat(row["date"])
    except ValueError:
        return False
    return True


def find_invalid_rows(path: Path) -> list:
    """Возвращает номера ошибочных строк без учёта заголовка."""
    with path.open(encoding="utf-16", newline="") as source:
        rows = csv.DictReader(source, delimiter=";")
        if sorted(rows.fieldnames or []) != sorted(PATTERNS):
            raise ValueError("Заголовок CSV не соответствует варианту 44")
        return [
            number for number, row in enumerate(rows) if not valid_row(row)
        ]


def main() -> None:
    path = Path(__file__).with_name(f"{VARIANT}.csv")
    invalid_rows = find_invalid_rows(path)
    checksum = calculate_checksum(invalid_rows)
    serialize_result(VARIANT, checksum)
    print(f"Строк с ошибками: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()

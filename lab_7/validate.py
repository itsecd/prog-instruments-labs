"""Проверка записей из файла 24.csv."""

import argparse
import csv
import re
from datetime import date
from pathlib import Path

from checksum import calculate_checksum, serialize_result

VARIANT = 24
PATTERNS = {
    "telephone": re.compile(r"\+7-\([0-9]{3}\)-[0-9]{3}-[0-9]{2}-[0-9]{2}"),
    "height": re.compile(r"(?!0\.00)[0-2]\.[0-9]{2}"),
    "inn": re.compile(r"[0-9]{12}"),
    "identifier": re.compile(r"[0-9]{2}-[0-9]{2}/[0-9]{2}"),
    "occupation": re.compile(r"[А-Яа-яЁёA-Za-z]+(?:[ -][А-Яа-яЁёA-Za-z]+)*"),
    "latitude": re.compile(r"-?(?:[1-8]?[0-9](?:\.[0-9]+)?|90(?:\.0+)?)"),
    "blood_type": re.compile(r"(?:A|B|AB|O)[+−]"),
    "issn": re.compile(r"[0-9]{4}-[0-9]{3}[0-9X]"),
    "uuid": re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I),
    "date": re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"),
}


def valid_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def row_pattern(fields: list[str]) -> re.Pattern[str]:
    """Составить выражение в порядке столбцов, указанном в заголовке."""
    parts = []
    for field in fields:
        pattern = PATTERNS[field]
        # Флаг нечувствительности к регистру нужен только для UUID.
        flags = "i" if pattern.flags & re.IGNORECASE else ""
        parts.append(f"(?{flags}:{pattern.pattern})")
    return re.compile(";".join(parts))


def invalid_rows(path: Path) -> list[int]:
    """Вернуть номера ошибочных строк, считая с нуля после заголовка."""
    errors = []
    with path.open(encoding="utf-16", newline="") as file:
        reader = csv.reader(file, delimiter=";")
        fields = next(reader, [])
        if len(fields) != len(PATTERNS) or set(fields) != PATTERNS.keys():
            raise ValueError("Заголовок не соответствует варианту 24")

        pattern = row_pattern(fields)
        date_index = fields.index("date")
        for number, row in enumerate(reader):
            # Ни одно допустимое значение в варианте 24 не содержит точку с запятой.
            if (
                len(row) != len(fields)
                or not pattern.fullmatch(";".join(row))
                or not valid_date(row[date_index])
            ):
                errors.append(number)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path(__file__).with_name("24.csv"))
    args = parser.parse_args()
    errors = invalid_rows(args.csv)
    checksum = calculate_checksum(errors)
    serialize_result(VARIANT, checksum)
    print(f"Ошибочных строк: {len(errors)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()

"""Проверка CSV-файла варианта 14 с помощью регулярных выражений."""

import csv
import datetime as dt
import re
from pathlib import Path

from checksum import calculate_checksum, serialize_result

VARIANT = 14
CSV_PATH = Path(__file__).parent / "data" / "14.csv"

# Каждое выражение проверяется целиком через fullmatch().
PATTERNS = {
    "telephone": re.compile(r"\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}"),
    "http_status_message": re.compile(r"\d{3} [A-Za-z]+(?: [A-Za-z]+)*"),
    "inn": re.compile(r"\d{12}"),
    "identifier": re.compile(r"\d{2}-\d{2}/\d{2}"),
    "ip_v4": re.compile(
        r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
        r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}"
    ),
    "latitude": re.compile(r"-?(?:90(?:\.0+)?|[0-8]?\d(?:\.\d+)?)"),
    "blood_type": re.compile(r"(?:A|B|AB|O)(?:\+|−)"),
    "isbn": re.compile(r"(?:\d-\d{5}-\d{3}-[\dX]|\d{3}-\d-\d{5}-\d{3}-\d)"),
    "uuid": re.compile(
        r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}"
    ),
    "date": re.compile(r"\d{4}-\d{2}-\d{2}"),
}


def is_valid_value(column: str, value: str) -> bool:
    """Проверить значение столбца по его формату."""
    if PATTERNS[column].fullmatch(value) is None:
        return False
    if column == "date":
        try:
            dt.date.fromisoformat(value)
        except ValueError:
            return False
    return True


def validate_csv(csv_path: Path = CSV_PATH) -> tuple[list[int], dict[str, int]]:
    """Вернуть номера строк с ошибками и количество ошибок по столбцам."""
    invalid_rows: set[int] = set()
    invalid_by_column = {column: 0 for column in PATTERNS}

    with csv_path.open("r", encoding="utf-16", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")
        if reader.fieldnames != list(PATTERNS):
            raise ValueError(
                f"Неожиданные столбцы CSV: {reader.fieldnames!r}"
            )

        for row_number, row in enumerate(reader):
            for column in PATTERNS:
                value = row[column]
                if value is None or not is_valid_value(column, value):
                    invalid_rows.add(row_number)
                    invalid_by_column[column] += 1

    return sorted(invalid_rows), invalid_by_column


def main() -> None:
    """Проверить файл, сохранить результат и вывести сводку."""
    invalid_rows, invalid_by_column = validate_csv()
    checksum = calculate_checksum(invalid_rows)
    serialize_result(VARIANT, checksum)

    print("Проверка завершена.")
    print(f"Строк с данными: 10000")
    for column, count in invalid_by_column.items():
        print(f"{column}: {count} невалидных значений")
    print(f"Невалидных строк: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()

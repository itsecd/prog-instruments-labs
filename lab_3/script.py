import csv
import re
from datetime import datetime

from checksum import calculate_checksum, serialize_result

PATTERNS = {
    "telephone": re.compile(r"^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$"),
    "http_status_message": re.compile(r"^\d{3} [A-Za-z][A-Za-z ]*$"),
    "snils": re.compile(r"^\d{11}$"),
    "identifier": re.compile(r"^\d{2}-\d{2}/\d{2}$"),
    "ip_v4": re.compile(
        r"^(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)$"
    ),
    "longitude": re.compile(
        r"^-?(?:180(?:\.0+)?|(?:1[0-7]\d|\d{1,2})(?:\.\d+)?)$"
    ),
    "blood_type": re.compile(r"^(?:A|B|AB|O)[+\u2212]$"),
    "isbn": re.compile(
        r"^(?:\d{3}-\d-\d{5}-\d{3}-\d|\d-\d{5}-\d{3}-\d)$"
    ),
    "locale_code": re.compile(r"^[a-z]{2}(?:-[a-z]{2})?$"),
    "date": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
}

VARIANT = 58
CSV_FILENAME = "58.csv"


def is_date_valid(value: str) -> bool:
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def is_row_valid(row: dict) -> bool:
    for column, pattern in PATTERNS.items():
        value = row.get(column, "")
        if not pattern.fullmatch(value):
            return False
    if not is_date_valid(row.get("date", "")):
        return False
    return True


def main():
    invalid_lines = []

    try:
        with open(CSV_FILENAME, encoding="utf-8", newline="") as csvfile:
            reader = csv.DictReader(csvfile, delimiter=";")
            for line_num, row in enumerate(reader, start=0):
                if not is_row_valid(row):
                    invalid_lines.append(line_num)
    except FileNotFoundError:
        print(f"Ошибка: Файл {CSV_FILENAME} не найден в текущей директории.")
        return

    print(f"Найдено невалидных строк: {len(invalid_lines)}")
    checksum_value = calculate_checksum(invalid_lines)
    print(f"Контрольная сумма: {checksum_value}")

    serialize_result(VARIANT, checksum_value)
    print("Результат успешно записан в result.json")


if __name__ == "__main__":
    main()
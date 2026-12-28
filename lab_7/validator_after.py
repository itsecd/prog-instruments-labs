"""Валидация данных варианта 86 с помощью регулярных выражений.

Оптимизированная версия validator.py (исходник из лабораторной №3):
- все регулярки компилируются один раз при импорте модуля;
- вместо DictReader строки читает csv.reader, а имена столбцов заменены
  индексами из заголовка, чтобы не строить словарь на каждую строку;
- вместо десяти отдельных match каждая строка целиком проверяется
  одним полным совпадением, собранным из тех же самых регулярок.
"""
import csv
import re
import sys

from checksum import calculate_checksum

PATTERNS = {
    "telephone": r"^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$",
    "http_status_message": r"^[1-5]\d{2} [A-Za-z][\w\s.,!()\-']*$",
    "inn": r"^\d{12}$",
    "identifier": r"^\d{2}-\d{2}/\d{2}$",
    "ip_v4": r"^(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}$",
    "latitude": r"^-?(?:[0-8]?\d(?:\.\d{1,6})?|90(?:\.0{1,6})?)$",
    "blood_type": r"^(?:AB|[ABO])[+−]$",
    "isbn": r"^(?:\d{3}-\d-\d{5}-\d{3}-\d|\d-\d{5}-\d{3}-[\dX])$",
    "uuid": r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    "date": r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$",
}


def build_row_pattern(header):
    """Собирает регулярку на строку по именам столбцов из заголовка csv."""
    parts = []
    for name in header:
        if name not in PATTERNS:
            return None
        parts.append(PATTERNS[name][1:-1])
    return re.compile("^(?:" + r");(?: ".join(parts) + ")$")


def find_invalid_rows(csv_path):
    """Читает csv и возвращает номера невалидных строк (нумерация с 0)."""
    invalid_rows = []
    with open(csv_path, encoding="utf-16", newline="") as csv_file:
        reader = csv.reader(csv_file, delimiter=";")
        header = next(reader)
        pattern = build_row_pattern(header)
        if pattern is None:
            raise ValueError("неизвестные столбцы в заголовке csv")
        for row_number, row in enumerate(reader):
            if not pattern.fullmatch(";".join(row)):
                invalid_rows.append(row_number)
    return invalid_rows


def main():
    if len(sys.argv) != 2:
        print("Использование: python validator_after.py <путь к csv-файлу>")
        sys.exit(1)
    invalid_rows = find_invalid_rows(sys.argv[1])
    checksum = calculate_checksum(invalid_rows)
    print("Невалидных строк:", len(invalid_rows))
    print("Контрольная сумма:", checksum)


if __name__ == "__main__":
    main()

"""Валидация данных варианта 86 с помощью регулярных выражений.

Скрипт читает csv-файл с данными, каждое поле строки проверяется своей
регуляркой. Номера невалидных строк (первая строка данных = 0) собираются
в список, по нему считается контрольная сумма через checksum.py.
Исходный файл варианта в кодировке utf-16 с разделителем ;.
"""
import csv
import re
import sys

from checksum import calculate_checksum

# Словарь: имя столбца -> регулярное выражение для проверки значения
PATTERNS = {
    # телефон строго вида +7-(909)-831-69-18: скобки, тире и +7 обязательны
    "telephone": r"^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$",
    # код 100-599, пробел, текстовое описание без спецсимволов
    "http_status_message": r"^[1-5]\d{2} [A-Za-z][\w\s.,!()\-']*$",
    # ИНН - 12 цифр подряд
    "inn": r"^\d{12}$",
    # идентификатор вида 62-71/26
    "identifier": r"^\d{2}-\d{2}/\d{2}$",
    # ip-адрес: 4 октета от 0 до 255
    "ip_v4": r"^(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}$",
    # широта WGS84: число от -90 до 90, до 6 знаков после точки
    "latitude": r"^-?(?:[0-8]?\d(?:\.\d{1,6})?|90(?:\.0{1,6})?)$",
    # группа крови ABO с резус-фактором; минус тут U+2212, а не обычный дефис
    "blood_type": r"^(?:AB|[ABO])[+\u2212]$",
    # ISBN-13 (3-1-5-3-1) и ISBN-10 (1-5-3-1), разделены дефисами
    "isbn": r"^(?:\d{3}-\d-\d{5}-\d{3}-\d|\d-\d{5}-\d{3}-[\dX])$",
    # uuid: 32 hex-символа, разбитые дефисами на 5 групп
    "uuid": r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    # дата YYYY-MM-DD: месяц 01-12, день 01-31
    "date": r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$",
}


def is_row_valid(row):
    """Возвращает True, если все поля строки прошли свои регулярки."""
    for name, pattern in PATTERNS.items():
        if not re.match(pattern, row[name]):
            return False
    return True


def find_invalid_rows(csv_path):
    """Читает csv и возвращает номера невалидных строк (нумерация с 0)."""
    invalid_rows = []
    with open(csv_path, encoding="utf-16", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")
        for row_number, row in enumerate(reader):
            if not is_row_valid(row):
                invalid_rows.append(row_number)
    return invalid_rows


def main():
    if len(sys.argv) != 2:
        print("Использование: python validator.py <путь к csv-файлу>")
        sys.exit(1)
    invalid_rows = find_invalid_rows(sys.argv[1])
    checksum = calculate_checksum(invalid_rows)
    print("Невалидных строк:", len(invalid_rows))
    print("Контрольная сумма:", checksum)


if __name__ == "__main__":
    main()

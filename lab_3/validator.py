"""Валидация CSV-файла с помощью регулярных выражений (лабораторная №3)."""
import csv
import re
from pathlib import Path
from typing import Dict, List, Pattern

CSV_ENCODING = "utf-16"
CSV_DELIMITER = ";"

# Минус в группе крови в исходных данных обозначен символом U+2212.
PATTERNS: Dict[str, Pattern[str]] = {
    "telephone": re.compile(r"\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}"),
    "http_status_message": re.compile(r"[1-5]\d{2} [A-Za-z]+(?: [A-Za-z]+)*"),
    "snils": re.compile(r"\d{11}"),
    "identifier": re.compile(r"\d{2}-\d{2}/\d{2}"),
    "ip_v4": re.compile(
        r"(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)"
    ),
    "longitude": re.compile(
        r"-?(?:180(?:\.0+)?|(?:1[0-7]\d|[1-9]?\d)(?:\.\d+)?)"
    ),
    "blood_type": re.compile(r"(?:A|B|AB|O)[+\u2212]"),
    "isbn": re.compile(r"(?:\d{3}-)?\d-\d{5}-\d{3}-\d"),
    "locale_code": re.compile(r"[a-z]{2}(?:-[a-z]{2})?"),
    "date": re.compile(
        r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    ),
}


def read_rows(path: Path) -> List[Dict[str, str]]:
    """Читает CSV и возвращает список строк-словарей (без заголовка)."""
    with open(path, encoding=CSV_ENCODING, newline="") as file:
        return list(csv.DictReader(file, delimiter=CSV_DELIMITER))


def is_row_valid(row: Dict[str, str]) -> bool:
    """Строка валидна, если все её поля полностью соответствуют шаблонам."""
    return all(
        pattern.fullmatch(row[field]) for field, pattern in PATTERNS.items()
    )


def find_invalid_rows(rows: List[Dict[str, str]]) -> List[int]:
    """Номера невалидных строк (первая строка данных имеет номер 0)."""
    return [i for i, row in enumerate(rows) if not is_row_valid(row)]


def count_invalid_by_field(rows: List[Dict[str, str]]) -> Dict[str, int]:
    """Количество невалидных значений по каждому полю (для отладки)."""
    return {
        field: sum(1 for row in rows if not pattern.fullmatch(row[field]))
        for field, pattern in PATTERNS.items()
    }

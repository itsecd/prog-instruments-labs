import csv
import json
import re
from collections import Counter
from pathlib import Path

from checksum import calculate_checksum

VARIANT = 61

COLUMN_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(
        r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    ),
    "http_status_message": re.compile(
        r"^\d{3} [A-Za-z][A-Za-z ]+$"
    ),
    "inn": re.compile(r"^\d{12}$"),
    "passport": re.compile(r"^\d{2} \d{2} \d{6}$"),
    "ip_v4": re.compile(
        r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|[01]?\d?\d)$"
    ),
    "latitude": re.compile(r"^-?\d{1,3}\.\d{3,6}$"),
    "hex_color": re.compile(r"^#[0-9a-f]{6}$"),
    "isbn": re.compile(
        r"^(?:\d{3}-\d-\d{5}-\d{3}-\d|\d-\d{5}-\d{3}-\d)$"
    ),
    "uuid": re.compile(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
    ),
    "time": re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{6}$"),
}


def load_csv(path: Path) -> list[dict[str, str]]:
    """Читает CSV-файл с разделителем ';' и автоопределением кодировки."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "cp1251"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Не удалось определить кодировку файла {path}")

    return list(csv.DictReader(text.splitlines(), delimiter=";"))


def is_valid_row(row: dict[str, str]) -> bool:
    """Проверяет, что все поля строки соответствуют регулярным выражениям."""
    for column, pattern in COLUMN_PATTERNS.items():
        value = row.get(column, "")
        if not pattern.fullmatch(value):
            return False
    return True


def find_invalid_rows(rows: list[dict[str, str]]) -> list[int]:
    """Возвращает номера невалидных строк (нумерация с 0 для первой строки данных)."""
    return [i for i, row in enumerate(rows) if not is_valid_row(row)]


def serialize_result(variant: int, checksum: str) -> None:
    """Сохраняет результат в result.json."""
    result = {"variant": str(variant), "checksum": checksum}
    result_path = Path(__file__).parent / "result.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def main() -> None:
    csv_path = Path(__file__).parent / f"{VARIANT}.csv"
    rows = load_csv(csv_path)

    errors_per_column: Counter[str] = Counter()
    for row in rows:
        for column, pattern in COLUMN_PATTERNS.items():
            value = row.get(column, "")
            if not pattern.fullmatch(value):
                errors_per_column[column] += 1

    print("Ошибки по столбцам:")
    for column, count in errors_per_column.most_common():
        print(f"  {column}: {count}")

    invalid = find_invalid_rows(rows)
    print(f"\nВсего невалидных строк: {len(invalid)}")
    checksum = calculate_checksum(invalid)
    print(f"Checksum: {checksum}")
    serialize_result(VARIANT, checksum)


if __name__ == "__main__":
    main()
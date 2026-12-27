import csv
import re
from pathlib import Path
from typing import Dict, List, Pattern

from checksum import calculate_checksum, serialize_result

VALIDATORS: Dict[str, Pattern[str]] = {
    'email': re.compile(
        r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$'
    ),
    'height': re.compile(r'^[12]\.\d{2}$'),
    'snils': re.compile(r'^\d{11}$'),
    'passport': re.compile(r'^\d{2} \d{2} \d{6}$'),
    'occupation': re.compile(r'^[a-zA-Zа-яА-ЯёЁ\s\-]+$'),
    'longitude': re.compile(
        r'^-?(?:180(?:\.0+)?|[0-9]{1,2}(?:\.\d+)?|1[0-7]\d(?:\.\d+)?)$'
    ),
    'hex_color': re.compile(r'^#[0-9a-fA-F]{6}$'),
    'issn': re.compile(r'^\d{4}-\d{4}$'),
    'locale_code': re.compile(r'^[a-z]{2}(?:-[a-z]{2})?$'),
    'time': re.compile(r'^\d{2}:\d{2}:\d{2}\.\d{6}$'),
}


def validate_field(field_name: str, value: str) -> bool:
    validator = VALIDATORS.get(field_name)
    if validator is None:
        return True
    return bool(validator.match(value))


def validate_row(row: Dict[str, str]) -> bool:
    return all(
        validate_field(field, row.get(field, ''))
        for field in VALIDATORS
    )


def find_invalid_rows(csv_path: Path) -> List[int]:
    invalid_rows: List[int] = []

    with open(csv_path, 'r', encoding='utf-16') as f:
        reader = csv.DictReader(f, delimiter=';')

        for i, row in enumerate(reader):
            if not validate_row(row):
                invalid_rows.append(i)

    return invalid_rows


def main() -> None:
    variant = 75
    csv_path = Path('75.csv')

    print(f"Валидация CSV-файла для варианта {variant}...")

    invalid_rows = find_invalid_rows(csv_path)
    print(f"Найдено невалидных строк: {len(invalid_rows)}")

    checksum = calculate_checksum(invalid_rows)
    print(f"Контрольная сумма: {checksum}")

    serialize_result(variant, checksum)
    print("Результат сохранен в result.json")


if __name__ == "__main__":
    main()

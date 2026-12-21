import csv
import json
import re
import checksum

import sys
sys.stdout.reconfigure(encoding="utf-8")


CSV_PATH = "59.csv"       
RESULT_PATH = "result.json" 

PATTERNS = {
    "email": re.compile(r"^[a-zA-Z0-9.]+@[a-zA-Z0-9.]+\.[a-zA-Z]+$"),
    "height": re.compile(r"^(?:0\.[5-9]\d|1\.\d{2}|2\.[0-5]\d)$"),
    "snils": re.compile(r"^\d{11}$"),
    "passport": re.compile(r"^\d{2} \d{2} \d{6}$"),
    "occupation": re.compile(r"^[A-Za-zА-Яа-яЁё]+(?:[ -][A-Za-zА-Яа-яЁё]+)*$"),
    "longitude": re.compile(r"^-?(?:180(?:\.0+)?|(?:1[0-7]\d|[1-9]?\d)\.\d+)$"),
    "hex_color": re.compile(r"^#[0-9a-fA-F]{6}$"),
    "issn": re.compile(r"^\d{4}-\d{4}$"),
    "locale_code": re.compile(r"^[a-z]{2}(?:-[a-z]{2})?$", re.IGNORECASE),
    "time": re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}$"),
}


def validate_row(row: dict) -> bool:
    for field, pattern in PATTERNS.items():
        value = row.get(field)
        if value is None or not pattern.fullmatch(value):
            return False
    return True


def serialize_result(variant: int, checksum_hash: str) -> None:
    data = {
        "variant": variant,
        "checksum": checksum_hash,
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    invalid_rows = []
    errors_per_column = {field: 0 for field in PATTERNS}

    with open(CSV_PATH, mode="r", encoding="utf-16", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row_idx, row in enumerate(reader):
            is_valid = True
            for field, pattern in PATTERNS.items():
                value = row[field]
                if not pattern.fullmatch(value):
                    errors_per_column[field] += 1
                    is_valid = False
            if not is_valid:
                invalid_rows.append(row_idx)

    print("Ошибок по столбцам:", errors_per_column)
    print(f"Всего невалидных строк: {len(invalid_rows)}")

    cs = checksum.calculate_checksum(invalid_rows)
    print(f"Контрольная сумма: {cs}")
    serialize_result(59, cs)


if __name__ == "__main__":
    main()
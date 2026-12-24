import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from checksum import calculate_checksum, serialize_result

OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"

PATTERNS = {
    name: re.compile(pattern)
    for name, pattern in {
        "email": r"[a-z0-9]+(?:\.[a-z0-9]+)*@(?:[a-z0-9]+\.)+[a-z]{2,}",
        "http_status_message": r"[1-5][0-9]{2} [A-Za-z]+(?: [A-Za-z]+)*",
        "snils": r"[0-9]{11}",
        "passport": r"[0-9]{2} [0-9]{2} [0-9]{6}",
        "ip_v4": rf"(?:{OCTET}\.){{3}}{OCTET}",
        "longitude": r"-?(?:(?:[0-9]{1,2}|1[0-7][0-9])(?:\.[0-9]+)?|180(?:\.0+)?)",
        "hex_color": r"#[a-fA-F0-9]{6}",
        "isbn": r"(?:[0-9]{3}-)?[0-9]+-[0-9]+-[0-9]+-[0-9X]",
        "locale_code": r"[a-z]{2}(?:-[a-z]{2})?",
        "time": r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]\.[0-9]{6}",
    }.items()
}
ISBN_LENGTHS = {10, 13}
VARIANT = 9


def valid_value(name: str, value: str) -> bool:
    if not PATTERNS[name].fullmatch(value):
        return False
    if name == "isbn":
        length = len(value.replace("-", ""))
        return length in ISBN_LENGTHS and (length == 10 or not value.endswith("X"))
    return True


def validate(path: Path) -> tuple[list[int], Counter[str]]:
    invalid_rows = []
    invalid_fields: Counter[str] = Counter()
    with path.open(encoding="utf-16", newline="") as source:
        reader = csv.reader(source, delimiter=";", strict=True)
        header = next(reader, [])
        if len(header) != len(PATTERNS) or set(header) != PATTERNS.keys():
            raise ValueError("Неожиданные столбцы CSV")
        for index, row in enumerate(reader):
            if len(row) != len(header):
                raise ValueError(f"Неверное число полей в строке {reader.line_num}")
            errors = [
                name for name, value in zip(header, row) if not valid_value(name, value)
            ]
            if errors:
                invalid_rows.append(index)
                invalid_fields.update(errors)
    return invalid_rows, invalid_fields


def main() -> None:
    parser = argparse.ArgumentParser(description="Валидация CSV варианта 9")
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    try:
        rows, fields = validate(args.csv_file)
        checksum = calculate_checksum(rows)
        serialize_result(VARIANT, checksum)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    for name in PATTERNS:
        print(f"{name}: {fields[name]}")
    print(f"Невалидных строк: {len(rows)}")
    print(checksum)


if __name__ == "__main__":
    main()

"""Validate the personal variant-21 CSV and calculate its invalid-row checksum."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from checksum import calculate_checksum

CSV_ENCODING = "utf-16"
CSV_DELIMITER = ";"
VARIANT = 21
CSV_PATH = Path(__file__).with_name(f"{VARIANT}.csv")

OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
ISBN = (
    r"(?:(?=(?:[0-9]-?){9}[0-9X]$)(?:[0-9]{1,5}-){3}[0-9X]"
    r"|(?=(?:[0-9]-?){12}[0-9]$)(?:[0-9]{1,5}-){4}[0-9])"
)
PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9]+(?:[._%+-][A-Za-z0-9]+)*@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"),
    "http_status_message": re.compile(r"[1-5]\d{2} [A-Za-z]+(?:[ -][A-Za-z]+)*"),
    "inn": re.compile(r"\d{12}"),
    "passport": re.compile(r"\d{2} \d{2} \d{6}"),
    "ip_v4": re.compile(rf"{OCTET}(?:\.{OCTET}){{3}}"),
    "latitude": re.compile(r"-?(?:90(?:\.0+)?|(?:[1-8]?\d)(?:\.\d+)?)"),
    "hex_color": re.compile(r"#[0-9A-Fa-f]{6}"),
    "isbn": re.compile(ISBN),
    "uuid": re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}"),
    "time": re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}"),
}


def invalid_row_numbers(csv_path: Path = CSV_PATH) -> list[int]:
    with csv_path.open(encoding=CSV_ENCODING, newline="") as file:
        reader = csv.DictReader(file, delimiter=CSV_DELIMITER)
        header = reader.fieldnames or []
        expected = list(PATTERNS)
        if header != expected:
            raise ValueError(f"Unexpected CSV header: {header!r}")
        invalid: list[int] = []
        for number, row in enumerate(reader):
            if any(PATTERNS[field].fullmatch(row.get(field, "")) is None for field in expected):
                invalid.append(number)
        return invalid


def main() -> None:
    rows = invalid_row_numbers()
    print(f"Invalid rows: {len(rows)}")
    print(f"Checksum: {calculate_checksum(rows)}")


if __name__ == "__main__":
    main()

"""Validate the CSV data for laboratory work 3, variant 2."""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from checksum import calculate_checksum, serialize_result


VARIANT = 2
DEFAULT_CSV = Path(__file__).with_name("2.csv")
OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"

PATTERNS = {
    "telephone": r"\+7-\([0-9]{3}\)-[0-9]{3}-[0-9]{2}-[0-9]{2}",
    "http_status_message": r"[1-5][0-9]{2} [A-Za-z]+(?: [A-Za-z]+)*",
    "snils": r"[0-9]{11}",
    "identifier": r"[0-9]{2}-[0-9]{2}/[0-9]{2}",
    "ip_v4": rf"{OCTET}(?:\.{OCTET}){{3}}",
    "longitude": (
        r"-?(?:(?:1[0-7][0-9]|[1-9]?[0-9])(?:\.[0-9]+)?"
        r"|180(?:\.0+)?)"
    ),
    "blood_type": r"(?:AB|A|B|O)[+\u2212]",
    "isbn": r"(?:[0-9]{3}-)?[0-9]-[0-9]{5}-[0-9]{3}-[0-9X]",
    "locale_code": r"[a-z]{2}(?:-[a-z]{2})?",
    "date": r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])",
}

VALIDATORS = {
    field: re.compile(pattern) for field, pattern in PATTERNS.items()
}


def validate_csv(file_path: Path) -> tuple[list[int], Counter]:
    """Return zero-based invalid row numbers and errors by column."""
    invalid_rows = []
    error_counts = Counter()

    with file_path.open(encoding="utf-16", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        if set(reader.fieldnames or []) != set(VALIDATORS):
            raise ValueError("Unexpected CSV columns")

        for row_number, row in enumerate(reader):
            invalid_fields = [
                field
                for field, regex in VALIDATORS.items()
                if not regex.fullmatch(row[field] or "")
            ]
            if invalid_fields:
                invalid_rows.append(row_number)
                error_counts.update(invalid_fields)

    return invalid_rows, error_counts


def main() -> None:
    """Validate the data and save the checksum."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", nargs="?", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    invalid_rows, error_counts = validate_csv(args.csv_file)
    checksum = calculate_checksum(invalid_rows)
    serialize_result(VARIANT, checksum)

    print("Errors by column:")
    for field in VALIDATORS:
        print(f"{field}: {error_counts[field]}")

    print(f"Invalid cells: {sum(error_counts.values())}")
    print(f"Invalid rows: {len(invalid_rows)}")
    print(f"Checksum: {checksum}")


if __name__ == "__main__":
    main()

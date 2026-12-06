"""Validate the CSV data for variant 65."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from checksum import calculate_checksum


OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
PATTERNS = {
    "email": r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*@[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)+",
    "http_status_message": r"[0-9]{3} [A-Za-z]+(?: [A-Za-z]+)*",
    "snils": r"[0-9]{11}",
    "passport": r"[0-9]{2} [0-9]{2} [0-9]{6}",
    "ip_v4": OCTET + r"(?:\." + OCTET + r"){3}",
    "longitude": r"-?(?:(?:1[0-7][0-9]|[1-9]?[0-9])(?:\.[0-9]+)?|180(?:\.0+)?)",
    "hex_color": r"#[0-9a-fA-F]{6}",
    "isbn": r"(?:[0-9]{3}-)?[0-9]-[0-9]{5}-[0-9]{3}-[0-9]",
    "locale_code": r"[a-z]{2}(?:-[a-z]{2})?",
    "time": r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]\.[0-9]{6}",
}
COMPILED = {name: re.compile(pattern) for name, pattern in PATTERNS.items()}


def validate_file(path: Path):
    """Return zero-based invalid row indices and invalid counts by column."""
    invalid_rows = []
    counts = Counter()
    with path.open(encoding="utf-16", newline="") as source:
        reader = csv.DictReader(source, delimiter=";")
        if reader.fieldnames is None or set(reader.fieldnames) != set(PATTERNS):
            raise ValueError(f"Unexpected columns: {reader.fieldnames}")
        for index, row in enumerate(reader):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV record at data row {index}")
            errors = [name for name, pattern in COMPILED.items()
                      if not pattern.fullmatch(row[name])]
            if errors:
                invalid_rows.append(index)
                counts.update(errors)
    return invalid_rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="Path to variant 65 CSV")
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    args = parser.parse_args()
    rows, counts = validate_file(args.csv_file)
    checksum = calculate_checksum(rows)
    result = {"variant": "65", "checksum": checksum}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Invalid rows: {len(rows)}")
    for name in PATTERNS:
        print(f"  {name}: {counts[name]}")
    print(f"Checksum: {checksum}")


if __name__ == "__main__":
    main()

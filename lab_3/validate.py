"""Validate variant 32 and write the checksum for the lab checker."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


PATTERNS = {
    "telephone": r"\+7-\([0-9]{3}\)-[0-9]{3}-[0-9]{2}-[0-9]{2}",
    "height": r"[0-9]\.[0-9]{2}",
    "inn": r"[0-9]{12}",
    "identifier": r"[0-9]{2}-[0-9]{2}/[0-9]{2}",
    "occupation": r"[A-Za-zА-Яа-яЁё]+(?:[ -][A-Za-zА-Яа-яЁё]+)*",
    "latitude": r"-?(?:(?:[0-8]?[0-9])(?:\.[0-9]+)?|90(?:\.0+)?)",
    "blood_type": r"(?:O|A|B|AB)[+−]",
    "issn": r"[0-9]{4}-[0-9]{4}",
    "uuid": (r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
             r"[0-9a-f]{4}-[0-9a-f]{12}"),
    "date": r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])",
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
    parser.add_argument("csv_file", type=Path, help="Path to variant 32 CSV")
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    args = parser.parse_args()
    rows, counts = validate_file(args.csv_file)
    checksum = hashlib.md5(json.dumps(sorted(rows)).encode("utf-8")).hexdigest()
    result = {"variant": "32", "checksum": checksum}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Invalid rows: {len(rows)}")
    for name in PATTERNS:
        print(f"  {name}: {counts[name]}")
    print(f"Checksum: {checksum}")


if __name__ == "__main__":
    main()

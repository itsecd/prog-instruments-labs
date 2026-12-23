"""Validate structured fields using a registry of compiled regular expressions."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Pattern


PATTERNS: dict[str, Pattern[str]] = {
    "email": re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"),
    "telephone": re.compile(r"^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$"),
    "http_status": re.compile(r"^[1-5]\d{2}\s+[A-Za-z][A-Za-z ]*$"),
    "height": re.compile(r"^(?:[0-2]\.\d{2})$"),
    "snils": re.compile(r"^\d{11}$"),
    "inn": re.compile(r"^\d{12}$"),
    "passport": re.compile(r"^\d{2}\s\d{2}\s\d{6}$"),
    "ipv4": re.compile(
        r"^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$"
    ),
    "hex_color": re.compile(r"^#[0-9A-Fa-f]{6}$"),
    "uuid": re.compile(
        r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-"
        r"[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"
    ),
}


@dataclass(frozen=True)
class ValidationIssue:
    row: int
    field: str
    value: str


def validate_row(row_number: int, row: dict[str, str]) -> list[ValidationIssue]:
    """Return all invalid cells in a row using the pattern registry."""
    issues: list[ValidationIssue] = []
    for field, pattern in PATTERNS.items():
        value = (row.get(field) or "").strip()
        if not pattern.fullmatch(value):
            issues.append(ValidationIssue(row_number, field, value))
    return issues


def validate_csv(path: str | Path) -> list[ValidationIssue]:
    """Validate all records in a CSV file."""
    issues: list[ValidationIssue] = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(PATTERNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            issues.extend(validate_row(row_number, row))
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    issues = validate_csv(args.csv_file)
    for issue in issues:
        print(f"row={issue.row} field={issue.field} value={issue.value!r}")
    print(f"Invalid cells: {len(issues)}")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())

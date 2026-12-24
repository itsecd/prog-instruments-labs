import csv
import json
from pathlib import Path

from checksum import calculate_checksum
from validator import CSV_PATH, PATTERNS, invalid_row_numbers


def test_variant_21_csv_uses_ten_validators() -> None:
    assert len(PATTERNS) == 10
    assert set(PATTERNS) == {
        "email",
        "http_status_message",
        "inn",
        "passport",
        "ip_v4",
        "latitude",
        "hex_color",
        "isbn",
        "uuid",
        "time",
    }


def test_variant_21_checksum_matches_result_file() -> None:
    rows = invalid_row_numbers(CSV_PATH)
    result_path = Path(__file__).with_name("result.json")
    result = json.loads(result_path.read_text(encoding="utf-8"))

    assert len(rows) == 1000
    assert calculate_checksum(rows) == result["checksum"]


def test_each_field_has_one_hundred_invalid_values() -> None:
    with CSV_PATH.open(encoding="utf-16", newline="") as source:
        records = list(csv.DictReader(source, delimiter=";"))
        invalid_counts = {
            field: sum(pattern.fullmatch(row[field]) is None for row in records)
            for field, pattern in PATTERNS.items()
        }

    assert set(invalid_counts.values()) == {100}

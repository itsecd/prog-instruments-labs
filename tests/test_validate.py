"""Тесты проверки CSV варианта 14."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from checksum import calculate_checksum  # noqa: E402
from validate import PATTERNS, validate_csv  # noqa: E402


def test_there_are_ten_validation_patterns() -> None:
    assert len(PATTERNS) == 10


def test_each_column_has_one_hundred_invalid_values() -> None:
    _, invalid_by_column = validate_csv()
    assert set(invalid_by_column.values()) == {100}


def test_invalid_rows_and_checksum() -> None:
    invalid_rows, _ = validate_csv()
    assert len(invalid_rows) == 1000
    assert calculate_checksum(invalid_rows) == "744286a00e3804d18d2986512170db52"

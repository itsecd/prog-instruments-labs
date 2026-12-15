"""CSV output unit tests using temporary files."""

import csv

import pytest

from catalog_parser.export import COLUMNS, write_csv


def test_csv_roundtrip(tmp_path):
    rows = [{"name": 'Кабель; "USB"', "sku": "AB-1234", "price_rub": "1.50",
             "availability": "В наличии"}]
    path = tmp_path / "products.csv"
    write_csv(path, rows)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        assert reader.fieldnames == list(COLUMNS)
        assert list(reader) == rows


def test_empty_csv_contains_header(tmp_path):
    path = tmp_path / "empty.csv"
    write_csv(path, [])
    assert path.read_text(encoding="utf-8-sig").splitlines() == [";".join(COLUMNS)]


def test_missing_parent_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_csv(tmp_path / "missing" / "products.csv", [])

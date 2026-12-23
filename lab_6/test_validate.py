"""Проверка полей, чтения CSV и нумерации ошибок для варианта 24."""

import csv
from pathlib import Path

import pytest

from validate import invalid_rows, is_valid

RECORD = {
    "telephone": "+7-(910)-590-72-99",
    "height": "1.79",
    "inn": "012345678901",
    "identifier": "20-24/48",
    "occupation": "Web-программист",
    "latitude": "-58.691349",
    "blood_type": "AB−",
    "issn": "4922-6966",
    "uuid": "45456cce-b440-4576-a4da-b3f47530254b",
    "date": "2024-02-29",
}


@pytest.fixture
def make_csv(tmp_path: Path):
    """Создать маленький файл такого же формата, как исходный 24.csv."""

    def write_csv(rows, fields=tuple(RECORD)) -> Path:
        path = tmp_path / "24.csv"
        with path.open("w", encoding="utf-16", newline="") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(fields)
            writer.writerows(rows)
        return path

    return write_csv


@pytest.mark.parametrize(("field", "value"), RECORD.items())
def test_valid_values(field, value):
    assert is_valid(field, value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("telephone", "+7-910-590-72-99"),
        ("height", "1,79"),
        ("inn", "0123456789012"),
        ("identifier", "20-24-48"),
        ("occupation", "Программист2"),
        ("latitude", "55.75°"),
        ("blood_type", "AB-"),  # Дефис вместо математического минуса
        ("issn", "49226966"),
        ("uuid", RECORD["uuid"] + "a"),
        ("date", "2024/02/29"),
    ],
)
def test_invalid_values(field, value):
    assert not is_valid(field, value)


@pytest.mark.parametrize(
    ("latitude", "expected"),
    [("-90", True), ("90.000", True), ("-90.0001", False), ("90.01", False), ("0", True)],
)
def test_latitude_limits(latitude, expected):
    assert is_valid("latitude", latitude) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1900-02-29", False), ("2000-02-29", True), ("2025-04-31", False), ("2025-04-30", True)],
)
def test_calendar_dates(value, expected):
    assert is_valid("date", value) is expected


def test_numbering_and_multiple_errors(make_csv):
    rows = [
        dict(RECORD, inn="", height="1").values(),
        RECORD.values(),
        dict(RECORD, date="2023-02-29").values(),
    ]
    assert invalid_rows(make_csv(rows)) == [0, 2]


def test_short_and_long_rows(make_csv):
    row = list(RECORD.values())
    assert invalid_rows(make_csv([row, row[:-1], [*row, "лишнее"]])) == [1, 2]


def test_column_order_does_not_matter(make_csv):
    fields = list(reversed(RECORD))
    row = [RECORD[field] for field in fields]
    assert invalid_rows(make_csv([row], fields)) == []


@pytest.mark.parametrize("fields", [list(RECORD)[:-1], [*list(RECORD)[:-1], "inn"]])
def test_bad_header(make_csv, fields):
    with pytest.raises(ValueError, match="Заголовок"):
        invalid_rows(make_csv([], fields))


def test_header_only(make_csv):
    assert invalid_rows(make_csv([])) == []


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        invalid_rows(tmp_path / "missing.csv")

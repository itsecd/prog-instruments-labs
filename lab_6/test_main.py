import csv

import pytest

from main import find_invalid_rows


# Các cột theo đúng thứ tự mà chương trình yêu cầu
HEADER = [
    "telephone",
    "http_status_message",
    "inn",
    "identifier",
    "ip_v4",
    "latitude",
    "blood_type",
    "isbn",
    "uuid",
    "date",
]


# Một dòng dữ liệu hợp lệ theo các regex trong main.py
VALID_ROW = {
    "telephone": "+7-(123)-456-78-90",
    "http_status_message": "200 OK",
    "inn": "123456789012",
    "identifier": "12-34/56",
    "ip_v4": "192.168.1.10",
    "latitude": "53.2",
    "blood_type": "A+",
    "isbn": "978-1-23456-789-0",
    "uuid": "123e4567-e89b-12d3-a456-426614174000",
    "date": "2026-11-29",
}


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-16", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def test_valid_row(tmp_path):
    path = tmp_path / "data.csv"
    write_csv(path, HEADER, [VALID_ROW.values()])

    invalid_rows, errors = find_invalid_rows(path)

    assert invalid_rows == []
    assert errors == dict.fromkeys(HEADER, 0)


def test_csv_without_data(tmp_path):
    path = tmp_path / "data.csv"
    write_csv(path, HEADER, [])

    invalid_rows, errors = find_invalid_rows(path)

    assert invalid_rows == []
    assert errors == dict.fromkeys(HEADER, 0)


def test_wrong_header(tmp_path):
    path = tmp_path / "data.csv"
    header = HEADER.copy()
    header[0] = "phone"
    write_csv(path, header, [])

    with pytest.raises(ValueError, match="Unexpected CSV columns"):
        find_invalid_rows(path)


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_wrong_cell_count(tmp_path, change):
    path = tmp_path / "data.csv"
    row = list(VALID_ROW.values())

    if change == "missing":
        row.pop()
    else:
        row.append("extra cell")

    write_csv(path, HEADER, [row])

    with pytest.raises(ValueError, match="Wrong number of cells in row 0"):
        find_invalid_rows(path)


@pytest.mark.parametrize(
    "address, expected_rows, expected_errors",
    [
        ("0.0.0.0", [], 0),
        ("255.255.255.255", [], 0),
        ("256.0.0.1", [0], 1),
    ],
)
def test_ipv4_boundaries(tmp_path, address, expected_rows, expected_errors):
    path = tmp_path / "data.csv"
    row = VALID_ROW.copy()
    row["ip_v4"] = address
    write_csv(path, HEADER, [row.values()])

    invalid_rows, errors = find_invalid_rows(path)

    assert invalid_rows == expected_rows
    assert errors["ip_v4"] == expected_errors


def test_two_errors_in_one_row(tmp_path):
    path = tmp_path / "data.csv"
    row = VALID_ROW.copy()
    row["telephone"] = "wrong phone"
    row["inn"] = "123"
    write_csv(path, HEADER, [row.values()])

    invalid_rows, errors = find_invalid_rows(path)

    assert invalid_rows == [0]
    assert errors["telephone"] == 1
    assert errors["inn"] == 1
    assert sum(errors.values()) == 2


def test_error_count_across_rows(tmp_path):
    path = tmp_path / "data.csv"
    bad_row = VALID_ROW.copy()
    bad_row["inn"] = "123"

    rows = [bad_row.values(), VALID_ROW.values(), bad_row.values()]
    write_csv(path, HEADER, rows)

    invalid_rows, errors = find_invalid_rows(path)

    assert invalid_rows == [0, 2]
    assert errors["inn"] == 2
    assert sum(errors.values()) == 2
import hashlib
import json
import logging
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from csv_validator import (
    calculate_checksum,
    detect_encoding,
    main,
    read_rows,
    save_result,
    setup_logging,
    validate_data,
    validate_row,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (b"\xff\xfe" + "hello".encode("utf-16-le"), "utf-16"),
        (b"\xef\xbb\xbfhello", "utf-8-sig"),
        ("hello".encode("utf-8"), "utf-8"),
        ("привет".encode("cp1251"), "cp1251"),
    ],
)
def test_detect_encoding(raw, expected):
    assert detect_encoding(raw) == expected


def test_validate_row_valid():
    row = {
        "email": "test@example.com",
        "height": "1.75",
        "snils": "12345678901",
        "passport": "12 34 567890",
        "occupation": "Инженер",
        "longitude": "45.123",
        "hex_color": "#AABBCC",
        "issn": "1234-5678",
        "locale_code": "ru-ru",
        "time": "12:34:56.789012",
    }
    assert validate_row(row) == []


def test_validate_row_invalid():
    row = {
        "email": "bad-email",
        "height": "999",
        "snils": "123",
    }
    errors = validate_row(row)
    assert "email" in errors
    assert "height" in errors
    assert "snils" in errors


def test_validate_data():
    rows = [
        {"email": "a@b.com"},
        {"email": "invalid"},
        {"email": "c@d.com"},
    ]
    assert validate_data(rows) == [1]


def test_calculate_checksum():
    assert calculate_checksum([]) == "d41d8cd98f00b204e9800998ecf8427e"
    expected = hashlib.md5("1,2".encode("utf-8")).hexdigest()
    assert calculate_checksum([1, 2]) == expected


def test_read_rows(tmp_path):
    file = tmp_path / "test.csv"
    file.write_text(
        "email;height\na@b.com;1.75\nc@d.com;2.00\n",
        encoding="utf-8",
    )
    rows = read_rows(file)
    assert len(rows) == 2
    assert rows[0]["email"] == "a@b.com"
    assert rows[1]["height"] == "2.00"


def test_save_result(tmp_path):
    output = tmp_path / "result.json"
    result = {"variant": "83", "checksum": "abc"}
    save_result(result, output)
    assert output.exists()
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data == result


@patch("csv_validator.logging.FileHandler")
@patch("csv_validator.logging.StreamHandler")
def test_setup_logging(mock_stream_handler, mock_file_handler, tmp_path):
    log_file = tmp_path / "app.log"
    logger = logging.getLogger("csv_validator")
    logger.handlers.clear()

    mock_stream_handler.return_value.level = logging.NOTSET
    mock_file_handler.return_value.level = logging.NOTSET

    try:
        setup_logging(log_file)
        assert len(logger.handlers) == 2
        mock_stream_handler.assert_called_once()
        mock_file_handler.assert_called_once_with(log_file, encoding="utf-8")
    finally:
        logger.handlers.clear()


@patch("csv_validator.save_result")
@patch("csv_validator.calculate_checksum", return_value="checksum123")
@patch("csv_validator.validate_data", return_value=[0, 2])
@patch("csv_validator.read_rows", return_value=[{}, {}, {}])
@patch("csv_validator.setup_logging")
def test_main_success(
    mock_setup,
    mock_read,
    mock_validate,
    mock_calc,
    mock_save,
):
    logger = logging.getLogger("csv_validator")
    logger.handlers.clear()

    try:
        main()

        mock_setup.assert_called_once()
        mock_read.assert_called_once()
        mock_validate.assert_called_once()
        mock_calc.assert_called_once_with([0, 2])
        mock_save.assert_called_once()

        args, _ = mock_save.call_args
        assert args[0] == {"variant": "83", "checksum": "checksum123"}
    finally:
        logger.handlers.clear()

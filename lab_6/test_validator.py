import json

import pytest

from . import validator as v


@pytest.mark.parametrize("value, expected", [
    ("-180.0", True), ("180.0", True), ("0.00", True),
    ("180.01", False), ("-180.01", False), ("10", False), ("", False),
])
def test_longitude(value, expected):
    assert v.validate_field(value, "longitude") is expected


@pytest.mark.parametrize("field, valid, invalid", [
    ("telephone", "+7-(111)-222-33-44", "111"),
    ("height", "1.80", "1.8"),
    ("snils", "00000000000", "0000"),
    ("identifier", "12-34/56", "12/34/56"),
    ("occupation", "Инженер-технолог", "Инженер2"),
    ("blood_type", "AB−", "C+"),
    ("issn", "1234-5678", "12345678"),
    ("locale_code", "ru-ru", "RU"),
    ("date", "2026-01-02", "02.01.2026"),
])
def test_field_format(field, valid, invalid):
    assert v.validate_field(valid, field)
    assert not v.validate_field(invalid, field)


def test_unknown_field():
    assert v.validate_field("", "comment")


def test_conversion_failure(monkeypatch):
    def fail(value):
        raise ValueError(value)

    monkeypatch.setattr(v, "float", fail, raising=False)
    assert not v.validate_longitude("1.0")


def test_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-16")
    rows, errors = v.validate_csv(path)
    assert rows == []
    assert set(errors) == set(v.PATTERNS) | {"longitude"}
    assert not any(errors.values())


def test_multiple_errors_count_once(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("height;longitude\n1.88;0.0\nbad;181.0\n;5.0\n", encoding="utf-16")
    rows, errors = v.validate_csv(path)
    assert rows == [1, 2]
    assert errors["height"] == [(1, "bad"), (2, "")]
    assert errors["longitude"] == [(1, "181.0")]


def test_quoted_separator(tmp_path):
    path = tmp_path / "quoted.csv"
    path.write_text('note;height\n"a;b";1.80\n', encoding="utf-16")
    assert v.validate_csv(path)[0] == []


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        v.validate_csv(tmp_path / "missing.csv")


def test_checksum_order():
    assert v.calculate_checksum([2, 1]) == "04cd0e0151f352e7fd414d694a604136"


def test_main_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "84.csv").write_text("height\nbad\n1.75\n", encoding="utf-16")
    v.main()
    report = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert report == {"variant": 84, "invalid_rows": [0], "checksum": v.calculate_checksum([0])}
    assert "height: 1" in capsys.readouterr().out

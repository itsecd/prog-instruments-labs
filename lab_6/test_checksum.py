"""Контрольная сумма, запись JSON и запуск из командной строки."""

import json
import runpy
import sys
from pathlib import Path

import pytest

import checksum
import validate


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([], "d751713988987e9331980363e24189ce"),
        ([0], "8d5162ca104fa7e79fe80fd92bb657fb"),
        ([2, 0], "6635d8e8b50fce682f2f7a19308db4ad"),
    ],
)
def test_checksum(rows, expected):
    assert checksum.calculate_checksum(rows) == expected


def test_checksum_keeps_input_order():
    rows = [3, 1, 2]
    assert checksum.calculate_checksum(rows) == checksum.calculate_checksum([1, 2, 3])
    assert rows == [3, 1, 2]


def test_save_result(tmp_path, monkeypatch):
    # Переносим место записи, чтобы тест не затронул рабочий result.json.
    monkeypatch.setattr(checksum, "__file__", str(tmp_path / "checksum.py"))
    checksum.serialize_result(24, "8d5162ca104fa7e79fe80fd92bb657fb")
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result == {"variant": "24", "checksum": "8d5162ca104fa7e79fe80fd92bb657fb"}


def test_cli(tmp_path, monkeypatch, capsys):
    path = tmp_path / "input.csv"
    header = ";".join(validate.PATTERNS)
    path.write_text(header + "\nкороткая;строка\n", encoding="utf-16")
    saved = []
    monkeypatch.setattr(sys, "argv", ["validate.py", str(path)])
    monkeypatch.setattr(checksum, "serialize_result", lambda n, value: saved.append((n, value)))

    runpy.run_path(str(Path(validate.__file__)), run_name="__main__")

    assert saved == [(24, "8d5162ca104fa7e79fe80fd92bb657fb")]
    output = capsys.readouterr().out
    assert "Ошибочных строк: 1" in output
    assert "Контрольная сумма: 8d5162ca104fa7e79fe80fd92bb657fb" in output

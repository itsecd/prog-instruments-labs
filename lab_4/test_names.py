from pathlib import Path

import pytest

import names


@pytest.mark.parametrize(
    "value,valid", [("Ёлкин", True), ("иваН", False), ("Peter", False), ("И", False)]
)
def test_name(value, valid):
    assert names.is_valid_name(value) is valid


def test_main(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("input.txt").write_text(
        "Фамилия: Яковлев\nИмя: Иван\nФамилия: плохо\nИмя: Алла\n"
        "Фамилия: Белов\nИмя: Марат\nФамилия: Белов\nИмя: Марат\nФамилия: Сидоров\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["names.py", "input.txt"])
    names.main()
    expected = "Белов М.\nБелов М.\nЯковлев И.\n"
    assert Path("lab1_var21_output.txt").read_text(encoding="utf-8") == expected
    assert capsys.readouterr().out == "Найдено корректных записей: 3\n" + expected


def test_missing_input(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["names.py", "missing.txt"])
    names.main()
    assert capsys.readouterr().out == "Файл не найден\n"
    assert not Path("lab1_var21_output.txt").exists()

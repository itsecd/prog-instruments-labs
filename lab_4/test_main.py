from pathlib import Path

import pytest

import main


@pytest.mark.parametrize(
    "value,valid", [("Ёлкин", True), ("иваН", False), ("Peter", False), ("И", False)]
)
def test_name(value, valid):
    assert main.is_valid_name(value) is valid


def test_main(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("input.txt").write_text(
        "Фамилия: Яковлев\nИмя: Иван\nФамилия: плохо\nИмя: Алла\n"
        "Фамилия: Белов\nИмя: Марат\nФамилия: Белов\nИмя: Марат\nФамилия: Сидоров\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["main.py", "input.txt"])
    main.main()
    expected = "Белов М.\nБелов М.\nЯковлев И.\n"
    assert Path("output.txt").read_text(encoding="utf-8") == expected
    assert capsys.readouterr().out == "Найдено корректных записей: 3\n" + expected


def test_missing_input(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["main.py", "missing.txt"])
    main.main()
    assert capsys.readouterr().out == "Файл не найден\n"
    assert not Path("output.txt").exists()
import builtins
from unittest.mock import patch

import pytest

import functions


class TestGetAge:
    @pytest.mark.parametrize(
        "date,expected",
        [
            ("01.01.2000", 25),
            ("31.12.2000", 24),
            ("15.06.1990", 35),
            ("15.10.1990", 34),
            ("08.09.2000", 25),
            ("10.09.2000", 24),
            ("09.09.2000", 24),
        ],
        ids=lambda v: str(v),
    )
    def test_get_age(self, date, expected):
        assert functions.get_age(date) == expected


class TestGetGroupType:
    @pytest.mark.parametrize(
        "gender,age,expected",
        [
            ("м", 0, "Мужчины 0-17"),
            ("м", 17, "Мужчины 0-17"),
            ("м", 18, "Мужчины 18-64"),
            ("м", 64, "Мужчины 18-64"),
            ("м", 65, "Мужчины 65+"),
            ("м", 100, "Мужчины 65+"),
            ("ж", 0, "Женщины 0-17"),
            ("ж", 17, "Женщины 0-17"),
            ("ж", 18, "Женщины 18-59"),
            ("ж", 59, "Женщины 18-59"),
            ("ж", 60, "Женщины 60+"),
            ("ж", 100, "Женщины 60+"),
        ],
        ids=lambda v: str(v),
    )
    def test_group_type(self, gender, age, expected):
        assert functions.get_group_type(gender, age) == expected


class TestReadFile:
    def test_read_file_ok(self, tmp_path):
        f = tmp_path / "data.txt"
        f.write_text("line1\nline2\n", encoding="utf8")
        result = functions.read_file(str(f))
        assert result == ["line1\n", "line2\n"]

    def test_read_file_missing(self, tmp_path):
        missing = tmp_path / "nope.txt"
        with pytest.raises(FileNotFoundError):
            functions.read_file(str(missing))


class TestSaveResult:
    def test_save_result_ok(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        stats = {"Мужчины 0-17": 1, "Женщины 18-59": 2, "Мужчины 65+": 0}
        functions.save_result(stats)
        content = (tmp_path / "result.txt").read_text(encoding="utf-8")
        assert "Мужчины 0-17: 1" in content
        assert "Женщины 18-59: 2" in content
        assert "Мужчины 65+: 0" in content

    def test_save_result_permission_error(self):
        with patch.object(
            builtins, "open", side_effect=PermissionError("Permission denied")
        ):
            with pytest.raises(PermissionError):
                functions.save_result({"test": 0})


class TestGetArgs:
    def test_get_args_with_file(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["main.py", "-f", "data.txt"])
        assert functions.get_args() == "data.txt"

    def test_get_args_without_file(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["main.py"])
        assert functions.get_args() is None


def _make_record(surname, name, gender, date, contact, city="Москва"):
    return [
        f"1) Фамилия: {surname}\n",
        f"2) Имя: {name}\n",
        f"3) Пол: {gender}\n",
        f"4) Дата рождения: {date}\n",
        f"5) Контакт: {contact}\n",
        f"6) Город: г. {city}\n",
    ]


class TestGetStatistics:
    def test_empty(self):
        result = functions.get_statistics([])
        assert all(v == 0 for v in result.values())

    def test_one_valid_male_record(self):
        lines = _make_record("Иванов", "Иван", "М", "01.01.2000", "+71234567890")
        result = functions.get_statistics(lines)
        assert result["Мужчины 18-64"] == 1
        assert sum(result.values()) == 1

    def test_one_valid_female_record(self):
        lines = _make_record("Иванова", "Анна", "Ж", "01.01.1950", "user@mail.ru")
        result = functions.get_statistics(lines)
        assert result["Женщины 60+"] == 1
        assert sum(result.values()) == 1

    def test_invalid_record_is_skipped(self):
        lines = _make_record("иванов", "Иван", "М", "01.01.2000", "+71234567890")
        result = functions.get_statistics(lines)
        assert sum(result.values()) == 0

    def test_multiple_records(self):
        lines = (
            _make_record("Иванов", "Иван", "М", "01.01.2000", "+71234567890")
            + _make_record("Петрова", "Анна", "Ж", "01.01.1950", "user@mail.ru")
            + _make_record("Сидоров", "Олег", "М", "01.01.1970", "8 123 456-78-90")
        )
        result = functions.get_statistics(lines)
        assert result["Мужчины 18-64"] == 2
        assert result["Женщины 60+"] == 1
        assert result["Мужчины 65+"] == 0
        assert sum(result.values()) == 3

from unittest.mock import patch

import pytest

import main as main_module


def _write_valid_input(tmp_path):
    f = tmp_path / "data.txt"
    f.write_text(
        "1) Фамилия: Иванов\n"
        "2) Имя: Иван\n"
        "3) Пол: М\n"
        "4) Дата рождения: 01.01.2000\n"
        "5) Контакт: +71234567890\n"
        "6) Город: г. Москва\n",
        encoding="utf8",
    )
    return f


class TestMain:
    def test_no_filename(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["main.py"])
        with pytest.raises(SystemExit) as exc:
            main_module.main()
        assert exc.value.code == 3
        out = capsys.readouterr().out
        assert "Usage:" in out

    def test_file_not_found(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["main.py", "-f", "/nope/file.txt"])
        with pytest.raises(SystemExit) as exc:
            main_module.main()
        assert exc.value.code == 1
        out = capsys.readouterr().out
        assert "ERROR: No such file or directory" in out

    def test_success(self, monkeypatch, tmp_path, capsys):
        input_file = _write_valid_input(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("sys.argv", ["main.py", "-f", str(input_file)])

        main_module.main()

        out = capsys.readouterr().out
        assert "Saved to 'result.txt'" in out
        result = tmp_path / "result.txt"
        assert result.exists()
        content = result.read_text(encoding="utf-8")
        assert "Мужчины 18-64: 1" in content

    def test_permission_error_on_save(self, monkeypatch, tmp_path, capsys):
        input_file = _write_valid_input(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("sys.argv", ["main.py", "-f", str(input_file)])

        with patch("functions.save_result", side_effect=PermissionError):
            with pytest.raises(SystemExit) as exc:
                main_module.main()

        assert exc.value.code == 2
        out = capsys.readouterr().out
        assert "Permisson Denied" in out

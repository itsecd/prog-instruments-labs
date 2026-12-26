import runpy
import sys
from pathlib import Path

import pytest

from lab_6 import main


def test_args_convert_to_paths(monkeypatch):
    """Проверка путей к файлам из аргументов командной строки."""
    monkeypatch.setattr(sys, "argv", ["main.py", "in.txt", "out.txt"])
    args = main.parse_args()

    assert args.input_file == Path("in.txt")
    assert args.output_file == Path("out.txt")


def test_missing_argument(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["main.py", "in.txt"])

    with pytest.raises(SystemExit) as exc:
        main.parse_args()

    assert exc.value.code == 2
    assert "output_file" in capsys.readouterr().err


def test_main_success(paths, monkeypatch, capsys, anna):
    source, target = paths
    monkeypatch.setattr(sys, "argv", ["main.py", str(source), str(target)])

    main.main()
    result = capsys.readouterr()

    assert result.out.strip() == "Количество подходящих анкет: 1"
    assert result.err == ""
    assert target.read_text(encoding="utf-8") == anna


def test_main_error(paths, monkeypatch, capsys):
    source, target = paths
    source.write_text("  ", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["main.py", str(source), str(target)])

    with pytest.raises(SystemExit) as exc:
        main.main()

    result = capsys.readouterr()
    assert exc.value.code == 1
    assert "Файл пуст" in result.err
    assert not result.out
    assert not target.exists()


def test_script_entrypoint(paths, monkeypatch, anna):
    """Запуск main.py с аргументами как при работе из консоли."""
    source, target = paths
    script = Path(main.__file__)
    monkeypatch.syspath_prepend(str(script.parent))
    monkeypatch.setattr(sys, "argv", [str(script), str(source), str(target)])

    runpy.run_path(str(script), run_name="__main__")

    assert target.read_text(encoding="utf-8") == anna

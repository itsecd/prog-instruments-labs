"""CLI orchestration with stubs and isolated end-to-end checks."""

import logging
import runpy
import sys
from pathlib import Path

import pytest

from catalog_parser import cli

ROOT = Path(__file__).resolve().parents[1]


def set_args(monkeypatch, source, output, log, *extra):
    monkeypatch.setattr(sys, "argv", ["main.py", str(source), str(output),
                                     "--log-file", str(log), *extra])


def test_cli_delegates_to_parser_and_writer(monkeypatch, tmp_path, capsys, catalog_path):
    output, log = tmp_path / "out.csv", tmp_path / "app.log"
    set_args(monkeypatch, catalog_path, output, log)
    calls = []
    rows = [{"sku": "AB-1234"}]

    def fake_config(level, path):
        calls.append(("configure", level, path))

    def fake_parse(text):
        calls.append(("parse", text))
        return rows, ["diagnostic"]

    def fake_write(path, data):
        calls.append(("write", path, data))

    monkeypatch.setattr(cli, "configure_logging", fake_config)
    monkeypatch.setattr(cli, "parse_catalog", fake_parse)
    monkeypatch.setattr(cli, "write_csv", fake_write)
    cli.main()
    assert calls == [("configure", "INFO", log),
                     ("parse", catalog_path.read_text(encoding="utf-8")),
                     ("write", output, rows)]
    assert not output.exists()
    assert capsys.readouterr().out.splitlines() == [
        "Сохранено товаров: 1", "Ошибок: 1", "diagnostic", f"CSV: {output}",
    ]


@pytest.mark.parametrize("failure,event", [("read", "input.failed"), ("write", "csv.failed")])
def test_io_failure(monkeypatch, tmp_path, catalog_path, caplog, isolated_logger, failure, event):
    source = tmp_path / "missing.html" if failure == "read" else catalog_path
    output = tmp_path / "output.csv"
    set_args(monkeypatch, source, output, tmp_path / "app.log")
    monkeypatch.setattr(cli, "configure_logging", lambda *_: None)
    calls = []

    def fail_write(*args):
        calls.append(args)
        raise OSError("simulated write failure")

    monkeypatch.setattr(cli, "write_csv", fail_write)
    with caplog.at_level(logging.ERROR, logger="catalog_parser"):
        with pytest.raises(SystemExit) as exc:
            cli.main()
    assert exc.value.code == 1
    assert len(calls) == (0 if failure == "read" else 1)
    record = next(r for r in caplog.records if event in r.message)
    assert record.levelno == logging.ERROR and record.exc_info is not None
    assert not output.exists()


@pytest.mark.parametrize("collision", ["input", "output"])
def test_log_path_collision(monkeypatch, tmp_path, catalog_path, capsys, collision):
    source, output = tmp_path / "input.html", tmp_path / "out.csv"
    original = catalog_path.read_bytes()
    source.write_bytes(original)
    set_args(monkeypatch, source, output, source if collision == "input" else output)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "Файл журнала должен отличаться" in capsys.readouterr().err
    assert source.read_bytes() == original and not output.exists()


def test_log_config_failure(monkeypatch, tmp_path, catalog_path, capsys):
    set_args(monkeypatch, catalog_path, tmp_path / "out.csv", tmp_path / "app.log")

    def fail_config(*_):
        raise OSError("cannot create log")

    monkeypatch.setattr(cli, "configure_logging", fail_config)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "Не удалось открыть журнал" in capsys.readouterr().err


@pytest.mark.parametrize("level,debug,info", [("DEBUG", True, True), ("INFO", False, True),
                                              ("WARNING", False, False)])
def test_real_entrypoint(monkeypatch, tmp_path, catalog_path, capsys, isolated_logger,
                         level, debug, info):
    output, log = tmp_path / "products.csv", tmp_path / "nested" / "events.log"
    set_args(monkeypatch, catalog_path, output, log, "--log-level", level)
    runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "Сохранено товаров: 6", "Ошибок: 3",
        "Карточка 7: неверное поле price: '12,5 ₽'",
        "Карточка 8: неверное поле sku: 'abc123'",
        "Карточка 9: поле availability отсутствует или повторяется", f"CSV: {output}",
    ]
    assert output.read_bytes() == (ROOT / "data" / "products.csv").read_bytes()
    journal = log.read_text(encoding="utf-8")
    assert journal.count("card.invalid") == 3
    assert ("card.accepted" in journal) == debug
    assert ("app.started" in journal) == info
    assert ("csv.written" in journal) == info
    assert "card.invalid" in captured.err
    assert "app.started" not in captured.out


def test_compatibility_import():
    import main
    from catalog_parser import export, parser

    assert main.main is cli.main
    assert main.clean_text is parser.clean_text
    assert main.parse_catalog is parser.parse_catalog
    assert main.write_csv is export.write_csv

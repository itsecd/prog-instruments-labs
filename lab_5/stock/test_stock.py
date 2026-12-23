import json
import os
import subprocess
import sys
from pathlib import Path


def run_stock(*args):
    return subprocess.run(
        [sys.executable, str(Path(__file__).with_name("stock.py")), "--json", *args],
        env={**os.environ, "PYTHONUTF8": "1"},
        encoding="utf-8",
        capture_output=True,
        check=True,
    )


def test_successful_batch_only_logs_start_and_total(tmp_path):
    source = tmp_path / "batch.json"
    rows = [{"id": i, "sku": "AB", "change": 1} for i in range(1000)]
    source.write_text(json.dumps(rows), encoding="utf-8")
    result = run_stock(str(source))
    assert json.loads(result.stdout) == [{"sku": "AB", "quantity": 1000}]
    assert len(result.stderr.splitlines()) == 2
    assert "Начало обработки: 1000" in result.stderr
    assert "Принято операций: 1000" in result.stderr


def test_default_keeps_warnings_and_errors():
    result = run_stock()
    assert "WARNING stock Повтор операции" in result.stderr
    assert "ERROR stock Недостаточно товара" in result.stderr
    assert "Проведено" not in result.stderr
    assert "Остаток" not in result.stderr


def test_debug_adds_details_without_changing_report():
    result = run_stock("--debug")
    assert result.stdout == run_stock().stdout
    assert "DEBUG stock Проведено 1: AB +5" in result.stderr
    assert "DEBUG stock Остаток AB: 5" in result.stderr

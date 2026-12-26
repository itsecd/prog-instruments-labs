"""Сравнение с результатом исходной программы на полном наборе анкет."""

import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def test_original_output(tmp_path):
    """Проверяем содержимое, порядок анкет и сообщение о количестве."""
    output = tmp_path / "output.txt"
    expected = (LAB / "tests" / "expected_output.txt").read_text(encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(LAB / "main.py"),
            str(LAB / "data.txt"),
            str(output),
        ],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )

    assert result.stdout.strip() == "Количество подходящих анкет: 7"
    assert output.read_text(encoding="utf-8") == expected

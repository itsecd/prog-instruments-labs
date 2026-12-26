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


def test_misleading_labels_and_invalid_encoding(tmp_path):
    """Проверяет отдельно оговорённые изменения обработки ошибочных данных."""
    source = tmp_path / "input.txt"
    output = tmp_path / "output.txt"
    command = [
        sys.executable,
        "-X",
        "utf8",
        str(LAB / "main.py"),
        str(source),
        str(output),
    ]
    source.write_text("НеИмя: Анна\nПол: ж", encoding="utf-8")

    subprocess.run(command, check=True, capture_output=True)
    assert output.read_bytes() == b""

    source.write_bytes(b"\xff")
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=False)
    assert result.returncode == 1
    assert "utf-8" in result.stderr.lower()
    assert "TypeError" not in result.stderr

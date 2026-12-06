import argparse
from pathlib import Path
from unittest.mock import patch

import pytest

from lab_6.caesar import caesar_cipher, main, parse_arguments


@pytest.fixture
def caesar_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Создаёт временную директорию data/ для запуска main() без побочных эффектов."""
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.mark.parametrize(
    ("text", "shift", "mode", "expected"),
    [
        ("АБВ", 1, "encrypt", "БВГ"),
        ("БВГ", 1, "decrypt", "АБВ"),
        ("Ёж", 1, "encrypt", "ЖЗ"),
        ("Я ", 1, "encrypt", " А"),
        ("А1!", 2, "encrypt", "В1!"),
        ("", 5, "encrypt", ""),
    ],
)
def test_caesar_cipher_modes(text: str, shift: int, mode: str, expected: str) -> None:
    assert caesar_cipher(text, shift, mode) == expected


def test_caesar_cipher_roundtrip() -> None:
    original = "ПРИВЕТ ПОКА"
    encrypted = caesar_cipher(original, 7, "encrypt")
    assert encrypted != original
    assert caesar_cipher(encrypted, 7, "decrypt") == original


@pytest.mark.parametrize(
    ("argv", "expected_decrypt"),
    [
        (["caesar.py"], False),
        (["caesar.py", "-d"], True),
        (["caesar.py", "--decrypt"], True),
    ],
)
def test_parse_arguments(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expected_decrypt: bool,
    ) -> None:
    monkeypatch.setattr("sys.argv", argv)
    args = parse_arguments()
    assert args.decrypt is expected_decrypt


def test_main_missing_key_file(
    caesar_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ) -> None:
    monkeypatch.setattr("sys.argv", ["caesar.py"])
    main()
    captured = capsys.readouterr()
    assert "File with key not found" in captured.out


def test_main_invalid_shift_value(
    caesar_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ) -> None:
    (caesar_workspace / "key.txt").write_text("not_an_int", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["caesar.py"])

    main()
    captured = capsys.readouterr()
    assert "contains invalid shift" in captured.out


def test_main_encrypt_and_decrypt_workflow(
    caesar_workspace: Path,
    capsys: pytest.CaptureFixture[str],
    ) -> None:
    (caesar_workspace / "key.txt").write_text("3", encoding="utf-8")
    (caesar_workspace / "input.txt").write_text("ТЕСТ", encoding="utf-8")

    with patch(
        "lab_6.caesar.parse_arguments",
        return_value=argparse.Namespace(decrypt=False),
    ):
        main()

    encrypted_file = caesar_workspace / "encrypt.txt"
    assert encrypted_file.exists()
    assert encrypted_file.read_text(encoding="utf-8") == "ХИФХ"

    with patch(
        "lab_6.caesar.parse_arguments",
        return_value=argparse.Namespace(decrypt=True),
    ):
        main()

    captured = capsys.readouterr()
    assert "ТЕСТ" in captured.out


def test_main_missing_input_and_encrypted_files(
    caesar_workspace: Path,
    capsys: pytest.CaptureFixture[str],
    ) -> None:
    (caesar_workspace / "key.txt").write_text("2", encoding="utf-8")

    with patch(
        "lab_6.caesar.parse_arguments",
        return_value=argparse.Namespace(decrypt=False),
    ):
        main()
    assert "Input file not found" in capsys.readouterr().out

    with patch(
        "lab_6.caesar.parse_arguments",
        return_value=argparse.Namespace(decrypt=True),
    ):
        main()
    assert "Input file not found" in capsys.readouterr().out
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from lab_6.decrypt import (
    calculate_frequencies,
    decrypt_text,
    generate_key,
    load_json,
    main,
    save_json,
)


@pytest.fixture
def decrypt_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Подготавливает рабочую директорию с папкой data/ и файлом частот."""
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return tmp_path


def test_save_and_load_json(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.json"
    payload = {"а": "о", "б": "е"}
    save_json(str(file_path), payload)

    assert load_json(str(file_path)) == payload


def test_load_json_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_json(str(tmp_path / "nonexistent.json"))


@pytest.mark.parametrize(
    ("text", "expected_order"),
    [
        ("", []),
        ("аааббв", ["а", "б", "в"]),
        ("яяяя", ["я"]),
    ],
)
def test_calculate_frequencies(text: str, expected_order: list[str]) -> None:
    freqs = calculate_frequencies(text)
    assert list(freqs.keys()) == expected_order
    if text:
        assert sum(freqs.values()) == pytest.approx(1.0)


def test_generate_key_maps_by_frequency() -> None:
    reference = {"о": 0.11, "е": 0.08, "а": 0.07}
    key_map = generate_key("фффххц", reference)
    assert key_map == {"ф": "о", "х": "е", "ц": "а"}


@pytest.mark.parametrize(
    ("text", "key_map", "expected"),
    [
        ("абв!", {"а": "о", "б": "е"}, "оев!"),
        ("", {"а": "о"}, ""),
        ("123", {"а": "о"}, "123"),
    ],
)
def test_decrypt_text(text: str, key_map: dict[str, str], expected: str) -> None:
    assert decrypt_text(text, key_map) == expected


def test_main_missing_input_or_frequencies(
    decrypt_workspace: Path,
    capsys: pytest.CaptureFixture[str],
    ) -> None:
    main()
    assert "Input file not found" in capsys.readouterr().out

    (decrypt_workspace / "data" / "cod8.txt").write_text("абб", encoding="utf-8")
    main()
    assert "No reference frequencies file" in capsys.readouterr().out


def test_main_creates_key_when_absent(
    decrypt_workspace: Path,
    capsys: pytest.CaptureFixture[str],
    ) -> None:
    (decrypt_workspace / "data" / "cod8.txt").write_text("фффх", encoding="utf-8")
    (decrypt_workspace / "frequencies.json").write_text(
        json.dumps({"о": 0.11, "е": 0.08}, ensure_ascii=False),
        encoding="utf-8",
    )

    main()

    key_file = decrypt_workspace / "data" / "key.json"
    out_file = decrypt_workspace / "data" / "decrypt.txt"
    assert key_file.exists()
    assert json.loads(key_file.read_text(encoding="utf-8")) == {"ф": "о", "х": "е"}
    assert out_file.read_text(encoding="utf-8") == "ооое"
    assert "Creating new key file" in capsys.readouterr().out


def test_main_uses_existing_key_without_regenerating(
    decrypt_workspace: Path,
    capsys: pytest.CaptureFixture[str],
    ) -> None:
    (decrypt_workspace / "data" / "cod8.txt").write_text("аб", encoding="utf-8")
    (decrypt_workspace / "frequencies.json").write_text("{}", encoding="utf-8")
    (decrypt_workspace / "data" / "key.json").write_text(
        json.dumps({"а": "м", "б": "и"}, ensure_ascii=False),
        encoding="utf-8",
    )

    with patch("lab_6.decrypt.generate_key") as mock_gen_key:
        main()
        mock_gen_key.assert_not_called()

    out_file = decrypt_workspace / "data" / "decrypt.txt"
    assert out_file.read_text(encoding="utf-8") == "ми"
    assert "Using key to decrypt" in capsys.readouterr().out
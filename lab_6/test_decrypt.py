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
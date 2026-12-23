"""Тесты чтения и записи файлов и разбора настроек."""

from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from errors import (
    FileWriteError,
    JsonFormatError,
    MissingFileError,
    SettingsError,
)
from io_utils import dump_blob, dump_json, load_blob, load_json
from settings import PATH_FIELDS, Settings, parse_settings


def test_json_roundtrip_keeps_cyrillic(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    data = {"name": "Хорев", "size": 192}

    dump_json(str(path), data)

    assert "Хорев" in path.read_text(encoding="utf-8")
    assert load_json(str(path)) == data


def test_load_json_errors(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    with pytest.raises(MissingFileError, match="missing.json"):
        load_json(str(tmp_path / "missing.json"))
    with pytest.raises(JsonFormatError, match="broken.json"):
        load_json(str(broken))


def test_blob_roundtrip_creates_directories(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "c.bin"

    dump_blob(str(path), b"\x00\xff data")

    assert load_blob(str(path)) == b"\x00\xff data"


def test_load_blob_missing(tmp_path: Path) -> None:
    with pytest.raises(MissingFileError):
        load_blob(str(tmp_path / "missing.bin"))


@pytest.mark.parametrize(
    "write",
    [
        lambda path: dump_blob(path, b"data"),
        lambda path: dump_json(path, {"a": 1}),
    ],
    ids=["blob", "json"],
)
def test_write_errors_are_wrapped(
    tmp_path: Path, write: Callable[[str], None]
) -> None:
    """Ошибка ОС при записи превращается в FileWriteError с путём."""
    path = str(tmp_path / "out")
    with (
        mock.patch.object(Path, "open", side_effect=PermissionError("denied")),
        pytest.raises(FileWriteError, match="out"),
    ):
        write(path)


def test_parse_settings_valid(settings: Settings) -> None:
    raw: dict[str, Any] = dict(settings)
    raw["extra"] = "игнорируется"

    parsed = parse_settings(raw, "config.json")

    assert parsed == settings
    assert "extra" not in parsed


def _without(settings: Settings, field: str) -> dict[str, Any]:
    data: dict[str, Any] = dict(settings)
    del data[field]
    return data


@pytest.mark.parametrize(
    ("patch", "reason"),
    [
        ({"key_size": "192"}, "key_size"),
        ({"key_size": True}, "key_size"),
        ({"key_size": None}, "key_size"),
        *[({field: 42}, field) for field in PATH_FIELDS],
    ],
)
def test_parse_settings_wrong_types(
    settings: Settings, patch: dict[str, Any], reason: str
) -> None:
    data: dict[str, Any] = {**settings, **patch}

    with pytest.raises(SettingsError, match=reason):
        parse_settings(data, "config.json")


@pytest.mark.parametrize("field", ["key_size", *PATH_FIELDS])
def test_parse_settings_missing_field(settings: Settings, field: str) -> None:
    with pytest.raises(SettingsError, match=field):
        parse_settings(_without(settings, field), "config.json")


@pytest.mark.parametrize("data", [[], "text", 42, None])
def test_parse_settings_not_object(data: object) -> None:
    with pytest.raises(SettingsError, match="JSON-объект"):
        parse_settings(data, "config.json")

"""Unit tests for file_io.py using isolated temporary directories (tmp_path)."""
import json

import pytest

import file_io
from exceptions import CryptoAppError


def test_read_file_returns_bytes(tmp_path):
    p = tmp_path / "data.bin"
    p.write_bytes(b"\x00\x01\x02hello")
    assert file_io.read_file(str(p)) == b"\x00\x01\x02hello"


def test_read_missing_file_raises(tmp_path):
    with pytest.raises(CryptoAppError, match="File not found"):
        file_io.read_file(str(tmp_path / "nope.bin"))


def test_save_creates_parent_directories(tmp_path):
    target = tmp_path / "a" / "b" / "out.bin"
    file_io.save_to_file(b"payload", str(target))
    assert target.read_bytes() == b"payload"


@pytest.mark.parametrize("data", [b"", b"x", bytes(range(256)), b"hello" * 100])
def test_save_read_roundtrip(tmp_path, data):
    target = tmp_path / "round.bin"
    file_io.save_to_file(data, str(target))
    assert file_io.read_file(str(target)) == data


def test_load_json_config(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"a": 1, "b": [1, 2]}), encoding="utf-8")
    assert file_io.load_json_config(str(p)) == {"a": 1, "b": [1, 2]}


def test_load_json_config_invalid_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CryptoAppError, match="Invalid JSON format"):
        file_io.load_json_config(str(p))


def test_load_json_config_missing_raises(tmp_path):
    with pytest.raises(CryptoAppError, match="File not found"):
        file_io.load_json_config(str(tmp_path / "absent.json"))


def test_save_json_config_roundtrip(tmp_path):
    p = tmp_path / "nested" / "cfg.json"
    config = {"constants": {"x": 1}, "paths": {"k": "v"}}
    file_io.save_json_config(config, str(p))
    assert json.loads(p.read_text(encoding="utf-8")) == config


def test_read_permission_error_raises(tmp_path, monkeypatch):
    p = tmp_path / "locked.bin"
    p.write_bytes(b"x")

    def deny(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr("builtins.open", deny)
    with pytest.raises(CryptoAppError, match="Permission denied"):
        file_io.read_file(str(p))


def test_save_permission_error_raises(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(file_io.os, "makedirs", deny)
    with pytest.raises(CryptoAppError, match="Permission denied to write"):
        file_io.save_to_file(b"x", str(tmp_path / "sub" / "out.bin"))
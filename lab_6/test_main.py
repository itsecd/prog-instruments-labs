import json
import sys
from unittest.mock import Mock

import main as app
import pytest


def test_request_settings_uses_defaults_for_empty_input(monkeypatch):
    defaults = {
        "private_key": "private.pem",
        "public_key": "public.pem",
        "symmetric_key": "key.bin",
    }
    answers = iter(["", "new-public.pem", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    settings = app.request_settings(defaults)

    assert settings == {
        "private_key": "private.pem",
        "public_key": "new-public.pem",
        "symmetric_key": "key.bin",
    }


def test_parse_args_rejects_multiple_modes(monkeypatch):
    command = ["main.py", "--gen", "settings.json", "--enc", "settings.json"]
    monkeypatch.setattr(sys, "argv", command)

    with pytest.raises(SystemExit) as error:
        app.parse_args()

    assert error.value.code == 2


def test_main_keeps_cli_override_for_current_run(tmp_path, monkeypatch):
    settings_file = tmp_path / "settings.json"
    defaults = {
        "private_key": "private.pem",
        "public_key": "public.pem",
        "symmetric_key": "key.bin",
        "key_size": 128,
    }
    settings_file.write_text(json.dumps(defaults), encoding="utf-8")
    command = ["main.py", "--gen", str(settings_file), "--key-size", "256"]
    monkeypatch.setattr(sys, "argv", command)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    generate = Mock()
    monkeypatch.setitem(app.MODES, "generation", ("Генерация", generate))

    app.main()

    generate.assert_called_once_with({**defaults, "key_size": 256})
    assert json.loads(settings_file.read_text(encoding="utf-8")) == defaults


def test_main_reports_missing_settings(tmp_path, monkeypatch, capsys):
    command = ["main.py", "--gen", str(tmp_path / "missing.json")]
    monkeypatch.setattr(sys, "argv", command)

    app.main()

    assert "Ошибка: Файл не найден" in capsys.readouterr().out


def test_hybrid_modes_restore_file(tmp_path):
    source = tmp_path / "input.bin"
    restored = tmp_path / "restored.bin"
    payload = "Открытый текст".encode()
    source.write_bytes(payload)
    settings = {
        "key_size": 256,
        "input_file": str(source),
        "encrypted_file": str(tmp_path / "encrypted.bin"),
        "decrypted_file": str(restored),
        "private_key": str(tmp_path / "keys" / "private.pem"),
        "public_key": str(tmp_path / "keys" / "public.pem"),
        "symmetric_key": str(tmp_path / "keys" / "key.bin"),
    }

    app.generation_mode(settings)
    app.encryption_mode(settings)
    app.decryption_mode(settings)

    assert restored.read_bytes() == payload

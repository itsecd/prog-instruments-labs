import sys
from unittest.mock import patch

import pytest

import main


def _set_argv(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["main.py", *args])


def test_main_generation_calls_scenarios(monkeypatch):
    """-gen → вызывается scenarios.generate_keys с настройками из cfg."""
    _set_argv(monkeypatch, ["--generation"])

    with patch("main.file_io.load_settings") as mock_load, \
         patch("main.scenarios.generate_keys") as mock_gen:
        mock_load.return_value = {
            "nonce": "n.bin",
            "encrypted_symmetric_key": "s.bin",
            "public_key": "pub.pem",
            "private_key": "priv.pem",
            "key_size": 32,
            "nonce_size": 16,
        }

        main.main()

        mock_load.assert_called_once_with("settings.json")
        mock_gen.assert_called_once_with(
            nonce_path="n.bin",
            encrypted_sym_key_path="s.bin",
            public_key_path="pub.pem",
            private_key_path="priv.pem",
            key_size=32,
            nonce_size=16,
        )


def test_main_encryption_calls_scenarios(monkeypatch):
    """-enc → вызывается scenarios.encrypt_data с правильными аргументами."""
    _set_argv(monkeypatch, ["--encryption"])

    with patch("main.file_io.load_settings") as mock_load, \
         patch("main.scenarios.encrypt_data") as mock_enc:
        mock_load.return_value = {
            "initial_file": "in.txt",
            "encrypted_file": "enc.bin",
            "private_key": "priv.pem",
            "encrypted_symmetric_key": "s.bin",
            "nonce": "n.bin",
            "key_size": 32,
            "nonce_size": 16,
        }

        main.main()

        mock_enc.assert_called_once_with(
            input_file="in.txt",
            private_key_path="priv.pem",
            encrypted_sym_key_path="s.bin",
            nonce_path="n.bin",
            output_file="enc.bin",
            nonce_size=16,
        )


def test_main_missing_settings_raises_runtime_error(monkeypatch, tmp_path):
    """Отсутствующий settings.json → main.main() кидает RuntimeError."""
    _set_argv(monkeypatch, [
        "--generation",
        "--settings",
        str(tmp_path / "missing.json"),
    ])

    with pytest.raises(RuntimeError, match="Ошибка загрузки настроек"):
        main.main()
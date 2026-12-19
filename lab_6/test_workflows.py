import logging
from unittest.mock import Mock

import pytest

import file_io
import key_generate
import data_encryption
import data_decryption
from exceptions import CryptoAppError


def test_run_generation_creates_three_artifacts(config):
    key_generate.run_generation(config)
    paths = config["paths"]
    assert file_io.read_file(paths["secret_key"]).startswith(b"-----BEGIN PRIVATE KEY-----")
    assert file_io.read_file(paths["public_key"]).startswith(b"-----BEGIN PUBLIC KEY-----")
    assert len(file_io.read_file(paths["symmetric_key"])) == 256  # RSA-2048 OAEP output


def test_full_encryption_decryption_roundtrip(config):
    key_generate.run_generation(config)
    plaintext = "Привет, мир! Hello, world!\n".encode("utf-8")
    file_io.save_to_file(plaintext, config["paths"]["initial_file"])

    data_encryption.run_encryption(config)
    data_decryption.run_decryption(config)

    assert file_io.read_file(config["paths"]["decrypted_file"]) == plaintext


def test_run_encryption_without_keys_raises(config):
    file_io.save_to_file(b"data", config["paths"]["initial_file"])
    with pytest.raises(CryptoAppError, match="File not found"):
        data_encryption.run_encryption(config)


def test_run_generation_saves_exactly_three_files(config, monkeypatch):
    """Behaviour test with a mock: run_generation must save 3 artifacts to the right paths."""
    mock_save = Mock(wraps=file_io.save_to_file)
    monkeypatch.setattr(file_io, "save_to_file", mock_save)

    key_generate.run_generation(config)

    assert mock_save.call_count == 3
    saved_paths = {call.args[1] for call in mock_save.call_args_list}
    assert saved_paths == {
        config["paths"]["secret_key"],
        config["paths"]["public_key"],
        config["paths"]["symmetric_key"],
    }


def test_generation_logs_success(config, caplog):
    with caplog.at_level(logging.INFO):
        key_generate.run_generation(config)
    assert "Key generation completed successfully" in caplog.text
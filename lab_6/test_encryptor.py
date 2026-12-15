"""Тесты шифрования."""
import os
import pytest
from src.encryptor import run_encryption


class TestEncryptor:
    """Режим шифрования."""

    def test_encryption_creates_output(self, tmp_dir, crypto_config, full_key_setup, sample_plaintext):
        """run_encryption создаёт непустой выходной файл."""
        output = os.path.join(tmp_dir, "encrypted.bin")
        run_encryption(
            input_file=sample_plaintext,
            private_key_path=full_key_setup["private_key"],
            encrypted_symmetric_key_path=full_key_setup["encrypted_symmetric_key"],
            output_file=output,
            crypto_config=crypto_config,
        )
        assert os.path.exists(output)
        assert os.path.getsize(output) > 0

    def test_encrypted_differs_from_plaintext(self, tmp_dir, crypto_config, full_key_setup, sample_plaintext):
        """Зашифрованные данные ≠ исходные."""
        output = os.path.join(tmp_dir, "encrypted.bin")
        run_encryption(
            input_file=sample_plaintext,
            private_key_path=full_key_setup["private_key"],
            encrypted_symmetric_key_path=full_key_setup["encrypted_symmetric_key"],
            output_file=output,
            crypto_config=crypto_config,
        )
        with open(sample_plaintext, "rb") as f:
            original = f.read()
        with open(output, "rb") as f:
            encrypted = f.read()
        assert original != encrypted
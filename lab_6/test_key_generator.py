"""Тесты генерации ключей."""
import os
import pytest
from unittest.mock import patch, MagicMock
from src.key_generator import run_key_generation


class TestKeyGenerator:
    """Генерация ключей гибридной системы."""

    def test_all_files_created(self, tmp_dir, crypto_config):
        """После run_key_generation создаются все 4 файла."""
        paths = {
            "public_key": os.path.join(tmp_dir, "pub.pem"),
            "private_key": os.path.join(tmp_dir, "priv.pem"),
            "symmetric_key": os.path.join(tmp_dir, "sym.key"),
            "encrypted_symmetric_key": os.path.join(tmp_dir, "enc.key"),
        }
        run_key_generation(crypto_config=crypto_config, **paths)
        for p in paths.values():
            assert os.path.exists(p)

    def test_symmetric_key_size(self, tmp_dir, crypto_config):
        """Размер симметричного ключа = symmetric_key_size."""
        paths = {
            "public_key": os.path.join(tmp_dir, "pub.pem"),
            "private_key": os.path.join(tmp_dir, "priv.pem"),
            "symmetric_key": os.path.join(tmp_dir, "sym.key"),
            "encrypted_symmetric_key": os.path.join(tmp_dir, "enc.key"),
        }
        run_key_generation(crypto_config=crypto_config, **paths)
        with open(paths["symmetric_key"], "rb") as f:
            assert len(f.read()) == crypto_config["symmetric_key_size"]

    # === НЕПРИМИТИВНЫЙ ТЕСТ №2: моки ===
    def test_key_generation_calls_correct_sequence(self, tmp_dir, crypto_config):
        """МОК: проверяем последовательность вызовов без реальной криптографии."""
        paths = {
            "public_key": "/tmp/pub.pem",
            "private_key": "/tmp/priv.pem",
            "symmetric_key": "/tmp/sym.key",
            "encrypted_symmetric_key": "/tmp/enc.key",
        }
        with patch("src.key_generator.generate_camellia_key", return_value=b"K" * 32) as mock_sym, \
             patch("src.key_generator.generate_rsa_keypair", return_value=(MagicMock(), MagicMock())) as mock_rsa, \
             patch("src.key_generator.save_public_key") as mock_save_pub, \
             patch("src.key_generator.save_private_key") as mock_save_priv, \
             patch("src.key_generator.encrypt_with_rsa", return_value=b"E" * 256) as mock_enc, \
             patch("src.key_generator.write_binary_file") as mock_write:

            run_key_generation(crypto_config=crypto_config, **paths)

            mock_sym.assert_called_once_with(crypto_config)
            mock_rsa.assert_called_once_with(crypto_config)
            mock_save_pub.assert_called_once()
            mock_save_priv.assert_called_once()
            mock_enc.assert_called_once_with(b"K" * 32, "/tmp/pub.pem")
            assert mock_write.call_count == 2  # симм. ключ + зашифрованный ключ
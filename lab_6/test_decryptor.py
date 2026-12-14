"""Тесты дешифрования."""
import os
import pytest
from src.encryptor import run_encryption
from src.decryptor import run_decryption


class TestDecryptor:
    """Режим дешифрования."""

    def test_full_roundtrip(self, tmp_dir, crypto_config, full_key_setup, sample_plaintext):
        """Полный цикл: шифрование → дешифрование → данные совпадают."""
        enc_path = os.path.join(tmp_dir, "enc.bin")
        dec_path = os.path.join(tmp_dir, "dec.txt")

        run_encryption(
            input_file=sample_plaintext,
            private_key_path=full_key_setup["private_key"],
            encrypted_symmetric_key_path=full_key_setup["encrypted_symmetric_key"],
            output_file=enc_path,
            crypto_config=crypto_config,
        )
        run_decryption(
            encrypted_file=enc_path,
            private_key_path=full_key_setup["private_key"],
            encrypted_symmetric_key_path=full_key_setup["encrypted_symmetric_key"],
            output_file=dec_path,
            crypto_config=crypto_config,
        )
        with open(sample_plaintext, "rb") as f:
            original = f.read()
        with open(dec_path, "rb") as f:
            decrypted = f.read()
        assert original == decrypted

    def test_tampered_ciphertext_no_output(self, tmp_dir, crypto_config, full_key_setup, sample_plaintext):
        """Повреждённый шифротекст → файл вывода не создаётся (ошибка перехвачена)."""
        enc_path = os.path.join(tmp_dir, "enc.bin")
        run_encryption(
            input_file=sample_plaintext,
            private_key_path=full_key_setup["private_key"],
            encrypted_symmetric_key_path=full_key_setup["encrypted_symmetric_key"],
            output_file=enc_path,
            crypto_config=crypto_config,
        )
        # Повреждаем байт в середине
        with open(enc_path, "rb") as f:
            data = bytearray(f.read())
        data[20] ^= 0xFF
        with open(enc_path, "wb") as f:
            f.write(data)

        dec_path = os.path.join(tmp_dir, "dec.txt")
        run_decryption(
            encrypted_file=enc_path,
            private_key_path=full_key_setup["private_key"],
            encrypted_symmetric_key_path=full_key_setup["encrypted_symmetric_key"],
            output_file=dec_path,
            crypto_config=crypto_config,
        )
        assert not os.path.exists(dec_path)
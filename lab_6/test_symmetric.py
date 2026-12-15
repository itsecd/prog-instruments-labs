"""Тесты Camellia."""
import os
import pytest
from src.symmetric import generate_camellia_key, encrypt_with_camellia, decrypt_with_camellia


class TestSymmetric:
    """Шифрование Camellia CBC."""

    def test_camellia_roundtrip(self, crypto_config):
        """Camellia round-trip: encrypt → decrypt возвращает исходные данные."""
        key = generate_camellia_key(crypto_config)
        plaintext = b"Test message for Camellia encryption!"
        encrypted = encrypt_with_camellia(plaintext, key, crypto_config)
        assert encrypted != plaintext
        assert decrypt_with_camellia(encrypted, key, crypto_config) == plaintext

    def test_camellia_wrong_key_raises(self, crypto_config):
        """Расшифровка неверным ключом → ValueError."""
        key1 = generate_camellia_key(crypto_config)
        key2 = generate_camellia_key(crypto_config)
        encrypted = encrypt_with_camellia(b"Secret", key1, crypto_config)
        with pytest.raises(ValueError):
            decrypt_with_camellia(encrypted, key2, crypto_config)
"""Тесты RSA-модуля."""
import os
import pytest
from src.asymmetric import (
    generate_rsa_keypair,
    save_public_key,
    load_public_key,
    encrypt_with_rsa,
    decrypt_with_rsa,
)


class TestAsymmetric:
    """Шифрование/расшифровка RSA."""

    def test_generate_and_save_public_key(self, tmp_dir, crypto_config):
        """Сгенерированный публичный ключ сохраняется и загружается."""
        _, public_key = generate_rsa_keypair(crypto_config)
        path = os.path.join(tmp_dir, "pub.pem")
        save_public_key(public_key, path)
        loaded = load_public_key(path)
        assert loaded.public_numbers() == public_key.public_numbers()

    def test_rsa_encrypt_decrypt_roundtrip(self, rsa_keypair):
        """RSA round-trip: encrypt → decrypt возвращает исходные 32 байта."""
        data = os.urandom(32)
        encrypted = encrypt_with_rsa(data, rsa_keypair["public"])
        assert encrypted != data
        assert decrypt_with_rsa(encrypted, rsa_keypair["private"]) == data

    def test_rsa_decrypt_with_wrong_key_raises(self, tmp_dir, crypto_config):
        """Расшифровка чужим приватным ключом → ValueError."""
        from src.asymmetric import generate_rsa_keypair, save_private_key
        pk2, _ = generate_rsa_keypair(crypto_config)
        wrong_priv = os.path.join(tmp_dir, "wrong.pem")
        save_private_key(pk2, wrong_priv)

        encrypted = encrypt_with_rsa(b"secret", rsa_keypair["public"])
        with pytest.raises(ValueError):
            decrypt_with_rsa(encrypted, wrong_priv)
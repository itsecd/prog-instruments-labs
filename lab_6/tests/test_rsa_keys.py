from unittest.mock import MagicMock, patch

import pytest

import rsa_keys


def test_generate_rsa_keys_too_small():
    """Слишком короткий ключ — ValueError."""
    with pytest.raises(ValueError, match="не менее 512"):
        rsa_keys.generate_rsa_keys(key_size=256)


def test_generate_rsa_keys_success():
    """Успешная генерация пары ключей минимально допустимого размера."""
    private_key, public_key = rsa_keys.generate_rsa_keys(key_size=1024)
    assert private_key is not None
    assert public_key is not None


@patch("rsa_keys.rsa.generate_private_key")
def test_generate_rsa_keys_uses_expected_exponent(mock_gen):
    """Мок: проверяем, что публичная экспонента = 65537 и key_size прокидывается."""
    mock_gen.return_value = MagicMock()
    rsa_keys.generate_rsa_keys(key_size=1024)
    mock_gen.assert_called_once_with(public_exponent=65537, key_size=1024)


def test_rsa_encrypt_decrypt_roundtrip(rsa_key_pair):
    """RSA + OAEP/SHA-256 обратим на валидных данных."""
    private_key, public_key = rsa_key_pair
    message = b"hello rsa"
    encrypted = rsa_keys.rsa_encrypt(public_key, message)

    assert rsa_keys.rsa_decrypt(private_key, encrypted) == message


def test_rsa_encrypt_too_large_data(rsa_key_pair):
    """Слишком длинные данные для OAEP/SHA-256 — ValueError."""
    _, public_key = rsa_key_pair
    # для 1024-битного ключа максимум ~62 байта, 200 — заведомо много
    with pytest.raises(ValueError, match="слишком велики"):
        rsa_keys.rsa_encrypt(public_key, b"x" * 200)


def test_load_public_key_not_found(tmp_path):
    """Отсутствующий файл ключа — FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        rsa_keys.load_public_key(str(tmp_path / "missing.pem"))
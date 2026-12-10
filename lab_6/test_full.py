import os
from unittest.mock import MagicMock, patch

import pytest
from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
from cryptography.hazmat.primitives.ciphers import modes
from decryption import apply_3des_decryption, decrypt, remove_padding
from encryption import apply_3des_encryption, apply_padding, encrypt
from key_gen import generate_keys, generate_symmetric_key
from main import main
from shared import deserialize, get_symmetric_key, serialize


def test_serialize_deserialize_roundtrip(tmp_path):
    """Тест функций сериализации/десериализации"""
    data = b"Hello, World! \x00\x01\x02"
    path = tmp_path/"test.bin"

    serialize(str(path), data)

    assert path.read_bytes() == data
    assert deserialize(str(path)) == data


@pytest.mark.parametrize("size_bits, expected_len", [(64, 8), (128, 16), (192, 24), (256, 32),])
def test_generate_symmetric_key_size(size_bits, expected_len):
    """Тест размера генерируемого симметричного ключа"""
    key = generate_symmetric_key(size_bits)
    assert len(key) == expected_len
    assert key != b"\x00" * expected_len


def test_3des_encryption_decryption():
    """Тест шифрование/дешифрования 3DES"""
    key = b"0123456789abcdef01234567"
    iv = b"12345678"
    data = b"Secret message that needs padding"

    padded = apply_padding(data, TripleDES.block_size)
    encrypted = apply_3des_encryption(padded, key, modes.CBC(iv))
    assert encrypted != padded

    decrypted = apply_3des_decryption(encrypted, key, modes.CBC(iv))
    unpadded = remove_padding(decrypted, TripleDES.block_size)
    assert unpadded == data


@pytest.mark.parametrize("data_len", [0, 1, 7, 8, 9, 16, 17, 100])
def test_3des_encryption_output_length(data_len):
    """Проверка длинны шифротекста при разных размерах входа"""
    key = b"0123456789abcdef01234567"
    iv = b"12345678"
    data = b"x" * data_len

    padded = apply_padding(data, TripleDES.block_size)
    encrypted = apply_3des_encryption(padded, key, modes.CBC(iv))

    assert len(encrypted) == len(padded)
    assert len(encrypted) % 8 == 0


@pytest.mark.parametrize("data_len", [0, 1, 7, 8, 9, 16, 17, 100])
def test_padding_length_is_multiple_of_block(data_len):
    """Проверка, что padding всегда кратен размеру блока """
    data = b"x" * data_len
    block_size_bits = TripleDES.block_size
    padded = apply_padding(data, block_size_bits)

    assert len(padded) % (block_size_bits // 8) == 0
    assert len(padded) >= len(data)


@pytest.mark.parametrize("data", [b"", b"a", b"12345678", b"123456789", b"a" * 100])
def test_apply_padding_remove_padding_roundtrip(data):
    """Тест на применение/удаление padding'а"""
    block_size_bits = TripleDES.block_size
    padded = apply_padding(data, block_size_bits)
    assert len(padded) % (block_size_bits // 8) == 0

    unpadded = remove_padding(padded, block_size_bits)
    assert unpadded == data


@pytest.mark.parametrize("mode, expected_func_name", [("gen", "generate_keys"), ("enc", "encrypt"), ("dec", "decrypt")])
def test_main_dispatch(mode, expected_func_name):
    """Тест с параметризованным моком. Проверка диспатчеризации в main"""
    settings = {"dummy": "settings"} # заглушка
    with patch(f"main.{expected_func_name}") as mock_func:
        main(settings, mode)
        mock_func.assert_called_once_with(settings)


def test_get_symmetric_key_with_mock():
    """Тест с моком. Получение симметричного ключа"""
    with patch("shared.deserialize") as mock_deserialize, patch("shared.load_pem_private_key") as mock_load_key:
        mock_deserialize.side_effect = [b"encrypted_key_bytes", b"private_key_bytes"]
        mock_private_key = MagicMock()
        expected_symmetric_key = b"0123456789abcdef"
        mock_private_key.decrypt.return_value = expected_symmetric_key
        mock_load_key.return_value = mock_private_key

        result = get_symmetric_key("sym_key_path", "secret_key_path")

        assert result == expected_symmetric_key
        mock_private_key.decrypt.assert_called_once()


def test_encrypt_decrypt_integration(tmp_path):
    """Интеграционный тест generate_keys, encrypt, decrypt"""
    settings = {
        "initial_file": f"{tmp_path}/initial.txt",
        "encrypted_file": f"{tmp_path}/encrypted.bin",
        "decrypted_file": f"{tmp_path}/decrypted.txt",
        "symmetric_key": f"{tmp_path}/sym_key.bin",
        "public_key": f"{tmp_path}/public.pem",
        "secret_key": f"{tmp_path}/secret.pem",
        "rsa_public_exponent": 65537,
        "rsa_key_size": 1024,
        "3des_init_vector": bytes([255, 241, 68, 43, 13, 31, 35, 86]),
        "3des_key_size": 128,
    }
    original_data = b"Secret of the universe"
    with open(settings["initial_file"], "wb") as f:
        f.write(original_data)

    generate_keys(settings)
    encrypt(settings)
    assert os.path.exists(settings["encrypted_file"])

    with open(settings["encrypted_file"], "rb") as f:
        encrypted_data = f.read()
    assert encrypted_data != original_data

    decrypt(settings)
    with open(settings["decrypted_file"], "rb") as f:
         decrypted_data = f.read()
    assert decrypted_data == original_data
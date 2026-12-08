import pytest
from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
from cryptography.hazmat.primitives.ciphers import modes
from decryption import apply_3des_decryption, remove_padding
from encryption import apply_3des_encryption, apply_padding
from key_gen import generate_symmetric_key
from shared import deserialize, serialize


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

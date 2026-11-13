"""Тесты генерации ключа 3DES и шифрования файлов."""

from pathlib import Path
from unittest import mock

import pytest

import tdes_crypto
from errors import KeySizeError
from tdes_crypto import decrypt_file_3des, encrypt_file_3des, make_3des_key

BLOCK = 8


@pytest.mark.parametrize(
    ("key_size", "expected_bytes"), [(64, 8), (128, 16), (192, 24)]
)
def test_make_3des_key_length(key_size: int, expected_bytes: int) -> None:
    assert len(make_3des_key(key_size)) == expected_bytes


@pytest.mark.parametrize("key_size", [0, 56, 100, 256, -64])
def test_make_3des_key_rejects_bad_size(key_size: int) -> None:
    with pytest.raises(KeySizeError, match=str(key_size)):
        make_3des_key(key_size)


def test_make_3des_key_uses_urandom() -> None:
    with mock.patch.object(
        tdes_crypto.os, "urandom", return_value=b"k" * 24
    ) as fake:
        key = make_3des_key(192)

    fake.assert_called_once_with(24)
    assert key == b"k" * 24


@pytest.mark.parametrize(
    "plaintext",
    [
        b"",
        b"1234567",
        b"12345678",
        "Чёрный вечер. Белый снег.".encode(),
        bytes(range(256)) * 10,
    ],
    ids=["empty", "short", "one-block", "cyrillic", "binary"],
)
def test_encrypt_decrypt_roundtrip(
    tmp_path: Path, tdes_key: bytes, plaintext: bytes
) -> None:
    source = tmp_path / "in.bin"
    encrypted = tmp_path / "enc.bin"
    decrypted = tmp_path / "out.bin"
    source.write_bytes(plaintext)

    encrypt_file_3des(str(source), str(encrypted), tdes_key)
    decrypt_file_3des(str(encrypted), str(decrypted), tdes_key)

    assert decrypted.read_bytes() == plaintext


def test_ciphertext_layout(tmp_path: Path, tdes_key: bytes) -> None:
    plaintext = b"x" * 20
    source = tmp_path / "in.bin"
    encrypted = tmp_path / "enc.bin"
    source.write_bytes(plaintext)

    encrypt_file_3des(str(source), str(encrypted), tdes_key)
    data = encrypted.read_bytes()

    # 8 байт IV + 20 байт текста, дополненные PKCS7 до 24.
    assert len(data) == BLOCK + 24
    assert plaintext not in data


def test_fixed_iv_gives_same_ciphertext(
    tmp_path: Path, tdes_key: bytes
) -> None:
    """С подменённым os.urandom IV фиксирован, и шифрование детерминировано."""
    source = tmp_path / "in.bin"
    source.write_bytes(b"secret message")
    first = tmp_path / "a.bin"
    second = tmp_path / "b.bin"

    with mock.patch.object(
        tdes_crypto.os, "urandom", return_value=b"\x00" * BLOCK
    ) as fake:
        encrypt_file_3des(str(source), str(first), tdes_key)
        encrypt_file_3des(str(source), str(second), tdes_key)

    assert fake.call_count == 2
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes()[:BLOCK] == b"\x00" * BLOCK


def test_random_iv_gives_different_ciphertext(
    tmp_path: Path, tdes_key: bytes
) -> None:
    source = tmp_path / "in.bin"
    source.write_bytes(b"secret message")
    first = tmp_path / "a.bin"
    second = tmp_path / "b.bin"

    encrypt_file_3des(str(source), str(first), tdes_key)
    encrypt_file_3des(str(source), str(second), tdes_key)

    assert first.read_bytes() != second.read_bytes()


def test_decrypt_with_wrong_key_fails(tmp_path: Path, tdes_key: bytes) -> None:
    source = tmp_path / "in.bin"
    encrypted = tmp_path / "enc.bin"
    source.write_bytes(b"some text to encrypt")
    # IV фиксирован, чтобы результат не зависел от случайности:
    # с неверным ключом паддинг изредка мог бы случайно оказаться корректным.
    with mock.patch.object(
        tdes_crypto.os, "urandom", return_value=b"\x01" * BLOCK
    ):
        encrypt_file_3des(str(source), str(encrypted), tdes_key)

    wrong_key = bytes(reversed(tdes_key))
    with (
        mock.patch.object(tdes_crypto, "dump_blob") as fake_dump,
        pytest.raises(ValueError, match="[Pp]adding"),
    ):
        decrypt_file_3des(str(encrypted), str(tmp_path / "out.bin"), wrong_key)

    fake_dump.assert_not_called()

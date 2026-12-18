from unittest.mock import patch

import pytest

import scenario2
import scenario3


@pytest.fixture
def key():
    return bytes(range(16))


def test_iv_prefix(key):
    iv = bytes(range(16, 32))
    with patch("scenario2.os.urandom", return_value=iv) as random_bytes:
        encrypted = scenario2.text_encrypt(b"abc", key)
    random_bytes.assert_called_once_with(16)
    assert encrypted[:16] == iv
    assert len(encrypted) == 32


@pytest.mark.parametrize("size", [0, 15, 17, 33])
def test_invalid_encryption_key(size):
    with pytest.raises(ValueError, match="Key must"):
        scenario2.text_encrypt(b"abc", bytes(size))


def test_invalid_decryption_key():
    with pytest.raises(ValueError, match="Key must"):
        scenario3.text_decrypt(bytes(32), bytes(15))


def test_short_iv(key):
    with pytest.raises(ValueError, match="too short"):
        scenario3.text_decrypt(bytes(15), key)


@pytest.mark.parametrize("size", [16, 17, 31, 33])
def test_bad_ciphertext_length(key, size):
    with pytest.raises(ValueError, match="Invalid ciphertext length"):
        scenario3.text_decrypt(bytes(size), key)


@pytest.mark.parametrize("data", [b"", b"x" * 15, b"x" * 16, b"x" * 17,
                                  "Привет".encode(), bytes(range(256))])
def test_round_trip(data, key):
    encrypted = scenario2.text_encrypt(data, key)
    assert scenario3.text_decrypt(encrypted, key) == data

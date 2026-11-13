"""Тесты работы с ключами RSA."""

from pathlib import Path
from unittest import mock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

import rsa_crypto
from errors import MissingFileError, PrivateKeyError
from rsa_crypto import (
    dump_private_key,
    dump_public_key,
    make_rsa_keys,
    read_private_key,
    unwrap_key,
    wrap_key,
)

RsaPair = tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]


def test_make_rsa_keys_parameters(rsa_pair: RsaPair) -> None:
    """Ключ создаётся с e = 65537 и длиной 2048, генератор подменён."""
    private_key, _ = rsa_pair
    with mock.patch.object(
        rsa_crypto.rsa, "generate_private_key", return_value=private_key
    ) as fake:
        made_private, made_public = make_rsa_keys()

    fake.assert_called_once_with(public_exponent=65537, key_size=2048)
    assert made_private is private_key
    assert (
        made_public.public_numbers()
        == private_key.public_key().public_numbers()
    )


@pytest.mark.parametrize("key_length", [8, 16, 24])
def test_wrap_unwrap_roundtrip(rsa_pair: RsaPair, key_length: int) -> None:
    private_key, public_key = rsa_pair
    symmetric_key = bytes(range(key_length))

    wrapped = wrap_key(symmetric_key, public_key)

    assert len(wrapped) == private_key.key_size // 8
    assert unwrap_key(wrapped, private_key) == symmetric_key


def test_wrap_is_randomized(rsa_pair: RsaPair) -> None:
    _, public_key = rsa_pair
    assert wrap_key(b"k" * 24, public_key) != wrap_key(b"k" * 24, public_key)


def test_unwrap_with_other_key_fails(rsa_pair: RsaPair) -> None:
    _, public_key = rsa_pair
    other_private = rsa.generate_private_key(
        public_exponent=65537, key_size=1024
    )
    wrapped = wrap_key(b"k" * 24, public_key)

    with pytest.raises(ValueError):  # noqa: PT011 - текст зависит от версии
        unwrap_key(wrapped, other_private)


def test_private_key_save_and_load(tmp_path: Path, rsa_pair: RsaPair) -> None:
    private_key, _ = rsa_pair
    path = tmp_path / "nested" / "private.pem"

    dump_private_key(private_key, str(path))
    loaded = read_private_key(str(path))

    assert path.read_bytes().startswith(b"-----BEGIN RSA PRIVATE KEY-----")
    assert loaded.private_numbers() == private_key.private_numbers()


def test_public_key_saved_as_pem(tmp_path: Path, rsa_pair: RsaPair) -> None:
    _, public_key = rsa_pair
    path = tmp_path / "public.pem"

    dump_public_key(public_key, str(path))
    loaded = serialization.load_pem_public_key(path.read_bytes())

    assert isinstance(loaded, rsa.RSAPublicKey)
    assert loaded.public_numbers() == public_key.public_numbers()


def test_read_private_key_rejects_garbage(tmp_path: Path) -> None:
    path = tmp_path / "broken.pem"
    path.write_bytes(b"this is not a key")

    with pytest.raises(PrivateKeyError):
        read_private_key(str(path))


def test_read_private_key_rejects_non_rsa(tmp_path: Path) -> None:
    ec_key = ec.generate_private_key(ec.SECP256R1())
    path = tmp_path / "ec.pem"
    path.write_bytes(
        ec_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )

    with pytest.raises(PrivateKeyError):
        read_private_key(str(path))


def test_read_private_key_missing_file(tmp_path: Path) -> None:
    with pytest.raises(MissingFileError):
        read_private_key(str(tmp_path / "nope.pem"))

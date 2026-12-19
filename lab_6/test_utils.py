"""Unit tests for the cryptographic primitives in utils.py."""
import os

import pytest

import utils
import file_io
from exceptions import CryptoAppError


# --- symmetric key generation -------------------------------------------------
def test_symmetric_key_has_configured_length(cfg):
    key = utils.generate_symmetric_key(cfg)
    assert len(key) == cfg.sm4_key_size_bytes


def test_symmetric_keys_are_random(cfg):
    assert utils.generate_symmetric_key(cfg) != utils.generate_symmetric_key(cfg)


# --- RSA ----------------------------------------------------------------------
def test_rsa_private_key_size(rsa_keypair):
    private_key, _ = rsa_keypair
    assert private_key.key_size == 2048


def test_rsa_public_exponent(rsa_keypair):
    _, public_key = rsa_keypair
    assert public_key.public_numbers().e == 65537


def test_derived_public_key_matches_private(rsa_keypair):
    private_key, public_key = rsa_keypair
    assert public_key.public_numbers() == private_key.public_key().public_numbers()


def test_private_key_pem_roundtrip(rsa_keypair):
    private_key, _ = rsa_keypair
    pem = utils.serialize_rsa_private_key(private_key)
    restored = utils.deserialize_rsa_private_key(pem)
    assert restored.private_numbers() == private_key.private_numbers()


def test_public_key_pem_header(rsa_keypair):
    _, public_key = rsa_keypair
    assert utils.serialize_rsa_public_key(public_key).startswith(b"-----BEGIN PUBLIC KEY-----")


def test_deserialize_invalid_pem_raises():
    with pytest.raises(CryptoAppError, match="Invalid RSA private key format"):
        utils.deserialize_rsa_private_key(b"not a pem key")


def test_symmetric_key_rsa_roundtrip(rsa_keypair, symmetric_key):
    private_key, public_key = rsa_keypair
    encrypted = utils.encrypt_symmetric_key(symmetric_key, public_key)
    assert utils.decrypt_symmetric_key(encrypted, private_key) == symmetric_key


def test_decrypt_symmetric_key_with_wrong_key_raises(rsa_keypair, symmetric_key, cfg):
    _, public_key = rsa_keypair
    other_private = utils.generate_rsa_private_key(cfg)
    encrypted = utils.encrypt_symmetric_key(symmetric_key, public_key)
    with pytest.raises(CryptoAppError, match="Symmetric key decryption failed"):
        utils.decrypt_symmetric_key(encrypted, other_private)


# --- SM4 data encryption (parametrized over many payload sizes) ---------------
@pytest.mark.parametrize("size", [0, 1, 15, 16, 17, 31, 32, 33, 1000])
def test_sm4_roundtrip_various_sizes(cfg, symmetric_key, size):
    plaintext = os.urandom(size)
    encrypted = utils.encrypt_data_sm4(plaintext, symmetric_key, cfg)
    assert utils.decrypt_data_sm4(encrypted, symmetric_key, cfg) == plaintext


def test_sm4_iv_makes_ciphertext_unique(cfg, symmetric_key):
    plaintext = b"same message"
    first = utils.encrypt_data_sm4(plaintext, symmetric_key, cfg)
    second = utils.encrypt_data_sm4(plaintext, symmetric_key, cfg)
    assert first != second  # random IV -> different ciphertext


def test_sm4_ciphertext_length(cfg, symmetric_key):
    plaintext = b"hello"  # 5 bytes -> one padded 16-byte block + 16-byte IV
    encrypted = utils.encrypt_data_sm4(plaintext, symmetric_key, cfg)
    assert len(encrypted) == 16 + 16


def test_sm4_decrypt_too_short_raises(cfg, symmetric_key):
    with pytest.raises(CryptoAppError, match="too short to contain IV"):
        utils.decrypt_data_sm4(b"short", symmetric_key, cfg)


def test_sm4_decrypt_tampered_raises(cfg, symmetric_key):
    encrypted = bytearray(utils.encrypt_data_sm4(b"hello world", symmetric_key, cfg))
    encrypted[-1] = 0  # corrupt PKCS7 padding -> unpadding must fail
    with pytest.raises(CryptoAppError, match="SM4 decryption failed"):
        utils.decrypt_data_sm4(bytes(encrypted), symmetric_key, cfg)


def test_get_decrypted_symmetric_key_from_files(tmp_path, rsa_keypair, symmetric_key):
    private_key, public_key = rsa_keypair
    paths = {
        "secret_key": str(tmp_path / "private.pem"),
        "symmetric_key": str(tmp_path / "enc_sym.key"),
    }
    file_io.save_to_file(utils.serialize_rsa_private_key(private_key), paths["secret_key"])
    file_io.save_to_file(utils.encrypt_symmetric_key(symmetric_key, public_key), paths["symmetric_key"])
    assert utils.get_decrypted_symmetric_key(paths) == symmetric_key
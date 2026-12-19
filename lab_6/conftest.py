import pytest

import utils


@pytest.fixture(scope="session")
def cfg():
    """Cryptographic constants matching settings.json."""
    return utils.CryptoConfig(
        sm4_key_size_bytes=16,
        sm4_block_size_bits=128,
        rsa_key_size_bits=2048,
        rsa_public_exponent=65537,
    )


@pytest.fixture(scope="session")
def rsa_keypair(cfg):
    """Generate one RSA key pair for the whole session (key generation is slow)."""
    private_key = utils.generate_rsa_private_key(cfg)
    public_key = utils.derive_rsa_public_key(private_key)
    return private_key, public_key


@pytest.fixture
def symmetric_key(cfg):
    """A fresh random SM4 key for each test."""
    return utils.generate_symmetric_key(cfg)


@pytest.fixture
def config(tmp_path):
    """A full app config whose paths live inside an isolated temporary directory."""
    return {
        "constants": {
            "sm4_key_size_bytes": 16,
            "sm4_block_size_bits": 128,
            "rsa_key_size_bits": 2048,
            "rsa_public_exponent": 65537,
        },
        "paths": {
            "initial_file": str(tmp_path / "data" / "secret.txt"),
            "encrypted_file": str(tmp_path / "data" / "secret.enc"),
            "decrypted_file": str(tmp_path / "data" / "decrypted.txt"),
            "symmetric_key": str(tmp_path / "keys" / "enc_sym.key"),
            "public_key": str(tmp_path / "keys" / "public.pem"),
            "secret_key": str(tmp_path / "keys" / "private.pem"),
        },
    }
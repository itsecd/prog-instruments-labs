"""Общие фикстуры."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import pytest
import tempfile


@pytest.fixture
def crypto_config():
    return {
        "block_size": 16,
        "symmetric_key_size": 32,
        "rsa_key_size": 2048,
        "rsa_public_exponent": 65537,
    }


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def rsa_keypair(tmp_dir, crypto_config):
    """Готовая пара RSA-ключей на диске."""
    from asymmetric import generate_rsa_keypair, save_public_key, save_private_key
    private_key, public_key = generate_rsa_keypair(crypto_config)
    pub_path = os.path.join(tmp_dir, "public.pem")
    priv_path = os.path.join(tmp_dir, "private.pem")
    save_public_key(public_key, pub_path)
    save_private_key(private_key, priv_path)
    return {"public": pub_path, "private": priv_path}


@pytest.fixture
def full_key_setup(tmp_dir, crypto_config):
    """Полная генерация ключей (RSA + Camellia + зашифрованный симм. ключ)."""
    from key_generator import run_key_generation
    paths = {
        "public_key": os.path.join(tmp_dir, "public.pem"),
        "private_key": os.path.join(tmp_dir, "private.pem"),
        "symmetric_key": os.path.join(tmp_dir, "symmetric.key"),
        "encrypted_symmetric_key": os.path.join(tmp_dir, "enc_sym.key"),
    }
    run_key_generation(
        public_key_path=paths["public_key"],
        private_key_path=paths["private_key"],
        symmetric_key_path=paths["symmetric_key"],
        encrypted_symmetric_key_path=paths["encrypted_symmetric_key"],
        crypto_config=crypto_config,
    )
    return paths


@pytest.fixture
def sample_plaintext(tmp_dir):
    path = os.path.join(tmp_dir, "plaintext.txt")
    with open(path, "wb") as f:
        f.write(b"Hello, Hybrid Crypto System! " * 10)
    return path
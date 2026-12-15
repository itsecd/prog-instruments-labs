import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pytest


@pytest.fixture(scope="session")
def rsa_key_pair():
    
    from rsa_keys import generate_rsa_keys
    return generate_rsa_keys(key_size=1024)


@pytest.fixture
def sample_settings(tmp_path):
    """Словарь настроек с валидными путями во временной директории."""
    return {
        "initial_file": str(tmp_path / "initial.txt"),
        "encrypted_file": str(tmp_path / "encrypted.bin"),
        "decrypted_file": str(tmp_path / "decrypted.txt"),
        "nonce": str(tmp_path / "nonce.bin"),
        "encrypted_symmetric_key": str(tmp_path / "sym_key.bin"),
        "public_key": str(tmp_path / "public.pem"),
        "private_key": str(tmp_path / "private.pem"),
        "key_size": 32,
        "nonce_size": 16,
    }
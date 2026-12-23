"""Общие фикстуры для тестов криптосистемы."""

import json
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

# Тесты запускаются из корня репозитория, а модули лежат в lab_6.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import Settings  # noqa: E402


@pytest.fixture(scope="session")
def rsa_pair() -> tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]:
    """Одна пара ключей RSA на все тесты: генерация довольно медленная."""
    private_key = rsa.generate_private_key(
        public_exponent=65537, key_size=2048
    )
    return private_key, private_key.public_key()


@pytest.fixture
def tdes_key() -> bytes:
    """Фиксированный 192-битный ключ 3DES."""
    return bytes(range(24))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Настройки, в которых все пути указывают во временный каталог."""
    return Settings(
        key_size=192,
        input_file=str(tmp_path / "input.txt"),
        encrypted_file=str(tmp_path / "encrypted.bin"),
        decrypted_file=str(tmp_path / "decrypted.txt"),
        symmetric_key=str(tmp_path / "keys" / "sym.bin"),
        public_key=str(tmp_path / "keys" / "public.pem"),
        private_key=str(tmp_path / "keys" / "private.pem"),
    )


@pytest.fixture
def config_file(tmp_path: Path, settings: Settings) -> Path:
    """config.json с настройками из фикстуры settings."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path

import os

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey

from file_io import write_bytes
from key_utils import AES_KEY_BITS, make_oaep


def generate_simmetric_key(size: int) -> bytes:
    """Генерация ключа для симметричного алгоритма
    Args:
        size: Размер AES-ключа в битах. Допустимые значения: 128, 192, 256"""
    if size not in AES_KEY_BITS:
        raise ValueError("Key size must be one of this: 128, 192, 256")
    key_size_in_bytes = size // 8
    aes_key = os.urandom(key_size_in_bytes)
    return aes_key


def generate_asymmetric_keys() -> tuple[RSAPrivateKey, RSAPublicKey]:
    """Генерация открытого и закрытого ключа для асимметричного алгоритма"""
    keys = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_key = keys
    public_key = keys.public_key()
    return private_key, public_key


def serialize_keys(public_key: RSAPublicKey, private_key: RSAPrivateKey) -> tuple[bytes, bytes]:
    """Возвращает открытый и закрытый ключи в формате PEM."""
    public_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return public_pem, private_pem


def encrypt_symmetric_key(key: bytes, public_key: RSAPublicKey) -> bytes:
    """Шифрует ключ AES открытым ключом RSA."""
    return public_key.encrypt(key, make_oaep())


def run_scenario1(enc_path: str, public_key_path: str, private_key_path: str, size: int) -> None:
    """Функция запуска сценария 1"""
    simmetric_key = generate_simmetric_key(size)
    private_key, public_key = generate_asymmetric_keys()
    public_pem, private_pem = serialize_keys(public_key, private_key)
    write_bytes(public_key_path, public_pem)
    write_bytes(private_key_path, private_pem)
    write_bytes(enc_path, encrypt_symmetric_key(simmetric_key, public_key))

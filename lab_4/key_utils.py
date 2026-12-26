"""Общие операции с ключами RSA и AES."""

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey
from cryptography.hazmat.primitives.ciphers import algorithms
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from file_io import read_bytes

AES_KEY_BITS = (128, 192, 256)
AES_KEY_BYTES = tuple(bits // 8 for bits in AES_KEY_BITS)
BLOCK_BITS = algorithms.AES.block_size
BLOCK_BYTES = BLOCK_BITS // 8


def validate_aes_key(key: bytes) -> None:
    """Проверяет длину ключа AES в байтах."""
    if len(key) not in AES_KEY_BYTES:
        raise ValueError("Key must be 128, 192, 256 bits long")


def make_oaep() -> padding.OAEP:
    """Возвращает параметры OAEP для обеих операций RSA."""
    return padding.OAEP(
        mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None
    )


def load_private_key(path: str) -> RSAPrivateKey:
    """
    Загрузка закрытого RSA-ключа из PEM-файла.
    :param path: путь к файлу с закрытым RSA-ключом
    :return: закрытый RSA-ключ
    """

    private_key = load_pem_private_key(read_bytes(path), password=None)

    if not isinstance(private_key, RSAPrivateKey):
        raise ValueError("Expected RSA private key")

    return private_key


def decrypt_symmetric_key(enc_key: bytes, private_key: RSAPrivateKey) -> bytes:
    """
    Дешифрование симметричного AES-ключа закрытым RSA-ключом.
    :param enc_key: зашифрованный симметричный AES-ключ
    :param private_key: закрытый RSA-ключ для дешифрования симметричного ключа
    :return: расшифрованный симметричный AES-ключ в виде байтов
    """

    return private_key.decrypt(enc_key, make_oaep())


def restore_aes_key(private_path: str, encrypted_path: str) -> bytes:
    """Загружает закрытый ключ RSA и восстанавливает ключ AES из файла."""
    private_key = load_private_key(private_path)
    return decrypt_symmetric_key(read_bytes(encrypted_path), private_key)

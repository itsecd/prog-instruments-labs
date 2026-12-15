"""Модуль асимметричной криптографии (RSA)"""
import logging
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes, serialization
from .utils import read_binary_file, write_binary_file

logger = logging.getLogger(__name__)


def generate_rsa_keypair(crypto_config: dict):
    """Генерация пары RSA ключей."""
    private_key = rsa.generate_private_key(
        public_exponent=crypto_config['rsa_public_exponent'],
        key_size=crypto_config['rsa_key_size']
    )
    logger.info(f"Сгенерирована пара RSA ключей (размер: {crypto_config['rsa_key_size']} бит)")
    return private_key, private_key.public_key()


def save_public_key(public_key, filepath: str) -> None:
    """Сохранение открытого ключа в PEM файл."""
    pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    )
    write_binary_file(filepath, pem)
    logger.info(f"Открытый ключ сохранен: {filepath}")


def save_private_key(private_key, filepath: str) -> None:
    """Сохранение закрытого ключа в PEM файл."""
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption()
    )
    write_binary_file(filepath, pem)
    logger.info(f"Закрытый ключ сохранен: {filepath}")


def load_public_key(filepath: str):
    """Загрузка открытого ключа из PEM файла."""
    data = read_binary_file(filepath)
    return serialization.load_pem_public_key(data)


def load_private_key(filepath: str):
    """Загрузка закрытого ключа из PEM файла."""
    try:
        data = read_binary_file(filepath)
        key = serialization.load_pem_private_key(data, password=None)
        logger.info(f"Закрытый ключ загружен: {filepath}")
        return key
    except FileNotFoundError:
        logger.error(f"Файл закрытого ключа не найден: {filepath}")
        raise
    except ValueError as e:
        logger.error(f"Ошибка загрузки закрытого ключа (неверный формат): {e}")
        raise


def encrypt_with_rsa(key_data: bytes, public_key_path: str) -> bytes:
    """Шифрование данных открытым RSA ключом."""
    public_key = load_public_key(public_key_path)
    return public_key.encrypt(
        key_data,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None
        )
    )


def decrypt_with_rsa(encrypted_data: bytes, private_key_path: str) -> bytes:
    """Расшифровка данных закрытым RSA ключом."""
    logger.info(f"Расшифровка RSA данных (ключ: {private_key_path})")
    private_key = load_private_key(private_key_path)
    try:
        result = private_key.decrypt(
            encrypted_data,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None
            )
        )
        logger.info(f"RSA расшифровка успешна ({len(result)} байт)")
        return result
    except Exception as e:
        logger.error(f"Ошибка RSA расшифровки: {e}")
        raise
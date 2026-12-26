import logging
import os

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey

from logging_config import file_operation

logger = logging.getLogger(__name__)


def ensure_output_file_can_be_created(path: str) -> None:
    """Проверяет, что выходной файл можно создать по указанному пути
    Args:
        path: Путь к выходному файлу"""
    if not path:
        raise ValueError("Output path must not be empty")
    parent_dir = os.path.dirname(os.path.abspath(path))
    if parent_dir and not os.path.isdir(parent_dir):
        raise FileNotFoundError(f"Output directory does not exist: {parent_dir}")


def generate_simmetric_key(size: int) -> bytes:
    """Генерация ключа для симметричного алгоритма
    Args:
        size: Размер AES-ключа в битах. Допустимые значения: 128, 192, 256"""
    if size not in [128, 192, 256]:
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


def serialize_keys(
    public_key: RSAPublicKey, public_pem: str, private_key: RSAPrivateKey, private_pem: str
) -> None:
    """Сериализация открытого и закрытого ключа"""
    with (
        file_operation(logger, "открытый ключ RSA", output=public_pem),
        open(public_pem, "wb") as public_out,
    ):
        public_out.write(
            public_key.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
    with (
        file_operation(logger, "закрытый ключ RSA", output=private_pem),
        open(private_pem, "wb") as private_out,
    ):
        private_out.write(
            private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    return


def encrypt_symmetric_key(key: bytes, public_key: RSAPublicKey, path: str) -> bytes:
    """Шифрование симметричного ключа открытым ключом"""
    ciphertext = public_key.encrypt(
        key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None
        ),
    )
    with (
        file_operation(logger, "зашифрованный ключ AES", output=path),
        open(path, "wb") as out,
    ):
        out.write(ciphertext)
    return ciphertext


def run_scenario1(enc_path: str, public_key_path: str, private_key_path: str, size: int) -> None:
    """Функция запуска сценария 1"""
    logger.info("Начало генерации ключей")
    simmetric_key = generate_simmetric_key(size)
    private_key, public_key = generate_asymmetric_keys()
    logger.info("Ключи RSA и AES сгенерированы")
    serialize_keys(public_key, public_key_path, private_key, private_key_path)
    encrypt_symmetric_key(simmetric_key, public_key, enc_path)
    logger.info("Ключи сохранены")

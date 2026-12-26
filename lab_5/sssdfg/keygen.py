import os

from cryptography.hazmat.primitives.asymmetric import rsa
from loguru import logger

import util


def volshebniy_kluch(key_length: int) -> bytes:
    """
    Генерирует ключ для алгоритма Camellia/AES длиной 128, 192 или 256 битов.
    На вход принимает длину ключа и возвращает ключ заданной длины.
    Принимает:
        key_length - длина ключа
    Возвращает:
        - ключ заданной длины
    Для нестандартных значений длины возвращает ошибку.
    """
    if key_length in [128, 192, 256]:
        key = os.urandom(key_length // 8)
        logger.info("Symmetric key generated ({} bits)", key_length)
        return key
    else:
        logger.error(
            "Uvinsk( Unsupported symmetric key length requested: {} bits",
            key_length,
        )
        raise RuntimeError(
            "Поддерживаются генерация ключей только длиной 128, 192, 256 битов."
        )


def asym_keygen(public_filepath: str, private_filepath: str) -> None:
    """
    Генерирует пару ключей RSA и сериализует их в .pem файлы.
    Приниает:
        public_filepath - путь для сохранения открытого ключа
        private_filepath - путь для сохранения закрытого ключа
    """
    try:
        logger.debug("Starting RSA-2048 key pair generation")
        keys = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        private_key = keys
        public_key = keys.public_key()
        util.write_public_key(public_filepath, public_key)
        util.write_private_key(private_filepath, private_key)
        logger.info(
            "RSA key pair generated and saved to {} & {}",
            public_filepath,
            private_filepath,
        )
        return
    except FileNotFoundError:
        logger.error(
            "Uvinsk( Failed to save RSA keys to {} & {}",
            public_filepath,
            private_filepath,
        )
        raise FileNotFoundError(f"Не удалось открыть файл {public_filepath}, увы")

import json

from cryptography.hazmat.primitives import serialization
from loguru import logger


def read_file(filepath: str) -> bytes:
    """
    Считывает и возвращает байты из файла
    Принимает:
        filepath - путь к файлу
    Возвращает:
        - считанные байты.
    """
    try:
        with open(filepath, "rb") as f:
            data = f.read()
        logger.debug("Pro4ital {} bytes from '{}'", len(data), filepath)
        return data
    except Exception as e:
        logger.error("Failed to read file '{}': {}", filepath, e)
        raise


def read_json_file(filepath: str) -> dict:
    """
    Чтение .json файла по указанному пути в словарь.
    Принимает:
        filepath - путь до .json файла.
    Возвращает:
        - словарь со считанными из файла данными
    """
    try:
        with open(filepath, "r") as fp:
            json_data = json.load(fp)
        logger.debug("JSON file '{}' loaded ({} keys)", filepath, len(json_data))
        return json_data
    except Exception as e:
        logger.error("Uvinsk( Failed to read JSON file '{}': {}", filepath, e)
        raise


def write_public_key(
    public_pem: str,
    public_key: bytes,
) -> None:
    """
    Функция для записей ключей асимметричного алгоритма в указанные файлы
    Принимает:
        public_pem - путь для сохранения открытого ключа
        public_key - открытый ключ
    """
    try:
        with open(public_pem, "wb") as public_out:
            public_out.write(
                public_key.public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo,
                )
            )
        logger.debug("Public key saved to '{}'", public_pem)
    except Exception as e:
        logger.error("Uvinsk( Failed to write public key to '{}': {}", public_pem, e)
        raise


def write_private_key(private_pem: str, private_key: bytes) -> None:
    """
    Функция для записей ключей асимметричного алгоритма в указанные файлы
    Принимает:
        private_pem - путь для сохранения закрытого ключа
        private_key - закрытый ключ
    """
    try:
        with open(private_pem, "wb") as private_out:
            private_out.write(
                private_key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.TraditionalOpenSSL,
                    encryption_algorithm=serialization.NoEncryption(),
                )
            )
        logger.debug("Private key saved to '{}'", private_pem)
    except Exception as e:
        logger.error("Uvinsk( Failed to write private key to '{}': {}", private_pem, e)
        raise


def write_file(filepath: str, text: str) -> None:
    """
    Функция для записи данных в файл
    Принимает:
        filepath - путь до файла для записи
        text - данные для записи
    """
    try:
        with open(filepath, "wb") as f:
            f.write(text)
        logger.debug("Zapisal {} bytes to '{}'", len(text), filepath)
    except Exception as e:
        logger.error("Uvinsk( Failed to write file '{}': {}", filepath, e)
        raise

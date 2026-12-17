import json
import logging
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.serialization import load_pem_private_key, load_pem_public_key
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey

logger = logging.getLogger(__name__)


def load_private_key(path_to_private: str) -> RSAPrivateKey | None:
    """
    Загрузка закрытого ключа из PEM файла
    """
    logger.debug("Чтение закрытого ключа из файла '%s'", path_to_private)
    try:
        with open(path_to_private, 'rb') as pem_in:
            private_bytes = pem_in.read()
        key = load_pem_private_key(private_bytes, password=None)
        logger.info("Закрытый ключ RSA успешно загружен из '%s'", path_to_private)
        return key
    except Exception as e:
        logger.error("Ошибка при загрузке закрытого ключа из '%s': %s", path_to_private, e)
        return None


def load_public_key(path_to_public: str):
    """
    Загрузка открытого ключа RSA из файла
    """
    logger.debug("Чтение открытого ключа из файла '%s'", path_to_public)
    try:
        with open(path_to_public, 'rb') as pem_in:
            public_bytes = pem_in.read()
        key = load_pem_public_key(public_bytes)
        logger.info("Открытый ключ RSA успешно загружен из '%s'", path_to_public)
        return key
    except Exception as e:
        logger.error("Ошибка при загрузке открытого ключа из '%s': %s", path_to_public, e)
        return None


def load_encrypt_symmetric_key(path_to_sym_key: str) -> bytes:
    """
    Загрузка зашифрованного симметричного ключа
    """
    logger.debug("Чтение зашифрованного симметричного ключа из '%s'", path_to_sym_key)
    try:
        with open(path_to_sym_key, mode='rb') as key_file:
            data = key_file.read()
        logger.debug(
            "Зашифрованный симметричный ключ загружен из '%s' (%d байт)",
            path_to_sym_key,
            len(data),
        )
        return data
    except Exception as e:
        logger.error("Ошибка при загрузке симметричного ключа из '%s': %s", path_to_sym_key, e)
        return b""


def load_json(path_to_json: str) -> dict:
    """
    Загрузка настроек из json файла
    """
    logger.debug("Загрузка файла настроек '%s'", path_to_json)
    try:
        with open(path_to_json, encoding='utf-8') as json_file:
            config = json.load(json_file)
        logger.debug("Настройки успешно загружены из '%s'", path_to_json)
        return config
    except FileNotFoundError:
        logger.warning(
            "Файл настроек '%s' не найден, используются значения по умолчанию",
            path_to_json,
        )
        return {}
    except Exception as e:
        logger.error("Ошибка при чтении JSON '%s': %s", path_to_json, e)
        return {}


def read_text_file(filepath: str) -> str:
    """
    Чтение исходного текста из файла
    """
    logger.debug("Чтение исходного текста из '%s'", filepath)
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        logger.info("Исходный текст прочитан из '%s' (%d символов)", filepath, len(content))
        return content
    except Exception as e:
        logger.error("Ошибка при чтении текстового файла '%s': %s", filepath, e)
        return ""


def write_text_file(text: str, filepath: str) -> None:
    """
    Запись расшифрованного текста в файл
    """
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(text)
        logger.info("Расшифрованный текст сохранён в '%s' (%d символов)", filepath, len(text))
    except Exception as e:
        logger.error("Ошибка при записи текста в '%s': %s", filepath, e)


def read_binary_file(filepath: str) -> bytes:
    """
    Чтение бинарных данных из файла
    """
    logger.debug("Чтение бинарных данных из '%s'", filepath)
    try:
        with open(filepath, 'rb') as f:
            data = f.read()
        logger.info("Бинарные данные прочитаны из '%s' (%d байт)", filepath, len(data))
        return data
    except Exception as e:
        logger.error("Ошибка при чтении бинарного файла '%s': %s", filepath, e)
        return b""


def write_binary_file(data: bytes, filepath: str) -> None:
    """
    Запись бинарных данных в файл
    """
    try:
        with open(filepath, 'wb') as f:
            f.write(data)
        logger.info("Зашифрованные данные сохранены в '%s' (%d байт)", filepath, len(data))
    except Exception as e:
        logger.error("Ошибка при записи бинарного файла '%s': %s", filepath, e)


def save_asym_keys(private_key, public_key, path_private: str, path_public: str) -> None:
    """
    Сохранение пары ключей RSA в PEM файлы
    """
    try:
        with open(path_private, 'wb') as priv_file:
            priv_file.write(
                private_key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.PKCS8,
                    encryption_algorithm=serialization.NoEncryption()
                )
            )
        with open(path_public, 'wb') as pub_file:
            pub_file.write(
                public_key.public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo
                )
            )
        logger.info(
            "Ключи RSA сохранены: закрытый -> '%s', открытый -> '%s'",
            path_private,
            path_public,
        )
    except Exception as e:
        logger.error("Ошибка при сохранении RSA ключей: %s", e)


def save_symmetric_key(encrypted_key: bytes, output_path: str) -> None:
    """
    Сохранение зашифрованного симметричного ключа в файл
    """
    try:
        with open(output_path, 'wb') as f:
            f.write(encrypted_key)
        logger.info(
            "Зашифрованный симметричный ключ сохранён в '%s' (%d байт)",
            output_path,
            len(encrypted_key),
        )
    except Exception as e:
        logger.error("Ошибка при сохранении симметричного ключа в '%s': %s", output_path, e)
import json
import os

from cryptography.hazmat.primitives import serialization


def _ensure_parent_dir(filepath: str) -> None:
    """Создаёт родительскую директорию для файла, если её ещё нет."""
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)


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
            return f.read()
    except Exception as e:
        print(f"Не удалось открыть файл {filepath}: {e}")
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
        return json_data
    except Exception as e:
        print(f"Не удалось открыть файл {filepath}: {e}")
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
        _ensure_parent_dir(public_pem)
        with open(public_pem, "wb") as public_out:
            public_out.write(
                public_key.public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo,
                )
            )
    except Exception as e:
        print(f"Не удалось сделать запись в файл {public_pem}: {e}")
        raise


def write_private_key(private_pem: str, private_key: bytes) -> None:
    """
    Функция для записей ключей асимметричного алгоритма в указанные файлы
    Принимает:
        private_pem - путь для сохранения закрытого ключа
        private_key - закрытый ключ
    """
    try:
        _ensure_parent_dir(private_pem)
        with open(private_pem, "wb") as private_out:
            private_out.write(
                private_key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.TraditionalOpenSSL,
                    encryption_algorithm=serialization.NoEncryption(),
                )
            )
    except Exception as e:
        print(f"Не удалось сделать запись в файл {private_pem}: {e}")
        raise


def write_file(filepath: str, text: bytes) -> None:
    """
    Функция для записи данных в файл
    Принимает:
        filepath - путь до файла для записи
        text - данные для записи
    """
    try:
        _ensure_parent_dir(filepath)
        with open(filepath, "wb") as f:
            f.write(text)
    except Exception as e:
        print(f"Не удалось сделать запись в файл {filepath}: {e}")
        raise

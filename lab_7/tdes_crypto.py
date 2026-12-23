"""Генерация ключа 3DES и шифрование файлов в режиме CBC."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
from cryptography.hazmat.primitives import padding as symmetric_padding
from cryptography.hazmat.primitives.ciphers import Cipher, modes

from errors import FileWriteError, KeySizeError, MissingFileError

CHUNK_SIZE = 1024 * 1024


def make_3des_key(key_size: int) -> bytes:
    """
    Генерирует ключ 3DES.

    :param key_size: длина ключа в битах, 64, 128 или 192
    :return: ключ 3DES
    """
    if key_size not in (64, 128, 192):
        raise KeySizeError(key_size)

    return os.urandom(key_size // 8)


@contextmanager
def _output_stream(file_path: str) -> Iterator[BinaryIO]:
    """Пишет во временный файл и заменяет целевой только после успешной записи."""
    path = Path(file_path)
    temp_path = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = temp_path.open("wb")
    except OSError as error:
        raise FileWriteError(file_path) from error

    try:
        with stream:
            yield stream
        os.replace(temp_path, path)
    except OSError as error:
        temp_path.unlink(missing_ok=True)
        raise FileWriteError(file_path) from error
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def encrypt_file_3des(
    input_file_path: str,
    output_file_path: str,
    key: bytes,
    chunk_size: int = CHUNK_SIZE,
) -> None:
    """
    Шифрует файл алгоритмом 3DES-CBC.

    :param input_file_path: путь к исходному файлу
    :param output_file_path: путь для сохранения зашифрованного файла
    :param key: ключ 3DES
    :param chunk_size: размер читаемого блока в байтах
    :return: None
    """
    if chunk_size <= 0 or chunk_size % 8 != 0:
        raise ValueError("Размер блока должен быть положительным и кратным 8.")

    iv = os.urandom(8)
    cipher = Cipher(TripleDES(key), modes.CBC(iv))
    encryptor = cipher.encryptor()
    padder = symmetric_padding.PKCS7(64).padder()

    try:
        source = Path(input_file_path).open("rb")
    except FileNotFoundError as error:
        raise MissingFileError(input_file_path) from error

    with source, _output_stream(output_file_path) as target:
        target.write(iv)
        while chunk := source.read(chunk_size):
            data = padder.update(chunk)
            if data:
                target.write(encryptor.update(data))
        tail = padder.finalize()
        target.write(encryptor.update(tail) + encryptor.finalize())


def decrypt_file_3des(
    input_file_path: str,
    output_file_path: str,
    key: bytes,
    chunk_size: int = CHUNK_SIZE,
) -> None:
    """
    Дешифрует файл алгоритмом 3DES-CBC.

    :param input_file_path: путь к зашифрованному файлу
    :param output_file_path: путь для сохранения расшифрованного файла
    :param key: ключ 3DES
    :param chunk_size: размер читаемого блока в байтах
    :return: None
    """
    if chunk_size <= 0 or chunk_size % 8 != 0:
        raise ValueError("Размер блока должен быть положительным и кратным 8.")

    try:
        source = Path(input_file_path).open("rb")
    except FileNotFoundError as error:
        raise MissingFileError(input_file_path) from error

    with source:
        iv = source.read(8)
        if len(iv) != 8:
            raise ValueError(f"Файл {input_file_path} повреждён или не зашифрован.")

        cipher = Cipher(TripleDES(key), modes.CBC(iv))
        decryptor = cipher.decryptor()
        unpadder = symmetric_padding.PKCS7(64).unpadder()

        with _output_stream(output_file_path) as target:
            while chunk := source.read(chunk_size):
                data = decryptor.update(chunk)
                if data:
                    target.write(unpadder.update(data))
            tail = decryptor.finalize()
            if tail:
                target.write(unpadder.update(tail))
            target.write(unpadder.finalize())

import os

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

import util


SYMMETRIC_ALGORITHMS = {
    "aes": algorithms.AES,
    "camellia": algorithms.Camellia,
}


def get_cipher_algorithm(name: str):
    algo = SYMMETRIC_ALGORITHMS.get(name.lower())
    if algo is None:
        supported = ", ".join(sorted(SYMMETRIC_ALGORITHMS))
        raise ValueError(
            f"Неподдерживаемый симметричный алгоритм '{name}'. Доступные: {supported}"
        )
    return algo


def encrypt_data(
    init_file: str,
    key: bytes,
    algorithm,
    block_size: int = 128,
    iv_size: int = 16,
) -> bytes:
    """
    Шифрует текст из файла по указанному алгоритму.
    На вход принимает путь до .txt файла с открытым текстом и ключ симметричного алгоритма.
    Принимает:
        init_file - путь до файла с открытым текстом
        key - ключ симметричного алгоритма
        algorithm - класс алгоритма шифрования
        block_size - размер блока для паддинга в битах
        iv_size - размер вектора инициализации в байтах
    Возвращает зашифрованный текст.
    """
    try:
        text = util.read_file(init_file)
        padder = padding.ANSIX923(block_size).padder()
        padded_text = padder.update(text) + padder.finalize()

        iv = os.urandom(iv_size)
        cipher = Cipher(algorithm(key), modes.CBC(iv))
        encryptor = cipher.encryptor()
        c_text = encryptor.update(padded_text) + encryptor.finalize()
        return iv + c_text
    except FileNotFoundError:
        raise FileNotFoundError(f"Не удалось открыть файл {init_file}, увы")


def decrypt_data(
    init_file: str,
    key: bytes,
    algorithm,
    block_size: int = 128,
    iv_size: int = 16,
) -> bytes:
    """
    Расшифровывает бинарный файл, зашифрованный симметричным алгоритмом.
    На вход принимает путь до файла с шифротекстом и ключ симметричного алгоритма.
    Принимает:
        init_file - путь до файла с шифротекстом
        key - ключ симметричного алгоритма
        algorithm - класс алгоритма шифрования
        block_size - размер блока для паддинга в битах
        iv_size - размер вектора инициализации в байтах
    Возвращает расшифрованный текст.
    """
    try:
        iv_c_text = util.read_file(init_file)
        iv = iv_c_text[:iv_size]
        c_text = iv_c_text[iv_size:]

        cipher = Cipher(algorithm(key), modes.CBC(iv))
        decryptor = cipher.decryptor()
        dc_text = decryptor.update(c_text) + decryptor.finalize()

        unpadder = padding.ANSIX923(block_size).unpadder()
        unpadded_dc_text = unpadder.update(dc_text) + unpadder.finalize()
        return unpadded_dc_text
    except FileNotFoundError:
        raise FileNotFoundError(f"Не удалось открыть файл {init_file}, увы")


def encrypt_data_camellia(
    init_file: str,
    key: bytes,
    block_size: int = 128,
    iv_size: int = 16,
) -> bytes:
    return encrypt_data(init_file, key, algorithms.Camellia, block_size, iv_size)


def encrypt_data_aes(
    init_file: str,
    key: bytes,
    block_size: int = 128,
    iv_size: int = 16,
) -> bytes:
    return encrypt_data(init_file, key, algorithms.AES, block_size, iv_size)


def decrypt_data_camellia(
    init_file: str,
    key: bytes,
    block_size: int = 128,
    iv_size: int = 16,
) -> bytes:
    return decrypt_data(init_file, key, algorithms.Camellia, block_size, iv_size)


def decrypt_data_aes(
    init_file: str,
    key: bytes,
    block_size: int = 128,
    iv_size: int = 16,
) -> bytes:
    return decrypt_data(init_file, key, algorithms.AES, block_size, iv_size)

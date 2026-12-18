import os

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from loguru import logger

import util


def encrypt_data(init_file: str, key: bytes, algorithm) -> bytes:
    """
    Шифрует текст из файла по указанному алгоритму.
    На вход принимает путь до .txt файла с открытым текстом и ключ симметричного алгоритма.
    Принимает:
        init_file - путь до файла с открытым текстом
        key - ключ симметричного алгоритма
    Возвращает зашифрованный текст.
    """
    try:
        text = util.read_file(init_file)
        padder = padding.ANSIX923(128).padder()
        padded_text = padder.update(text) + padder.finalize()
        logger.debug(
            f"Plaintext from {init_file} padded with ANSIX923 ({len(text)} -> {len(padded_text)} bytes)"
        )

        iv = os.urandom(16)
        cipher = Cipher(algorithm(key), modes.CBC(iv))
        encryptor = cipher.encryptor()
        c_text = encryptor.update(padded_text) + encryptor.finalize()
        result = iv + c_text
        logger.info(
            f"File '{init_file}' encrypted using {algorithm.__name__} ({len(result)} bytes)"
        )
        return result
    except FileNotFoundError:
        logger.error(f"Uvinsk( Input file for encryption not found: '{init_file}'")
        raise FileNotFoundError(f"Не удалось открыть файл {init_file}, увы")


def decrypt_data(init_file: str, key: bytes, algorithm) -> bytes:
    """
    Расшифровывает бинарный файл, зашифрованный алгоритмом Camellia.
    На вход принимает путь до файла с шифротекстом  и ключ симметричного алгоритма.
    Принимает:
        init_file - путь до файла с шифротекстом
        key - ключ симметричного алгоритма
    Возвращает расшифрованный текст.
    """
    try:
        iv_c_text = util.read_file(init_file)
        iv = iv_c_text[:16]
        c_text = iv_c_text[16:]
        logger.debug(
            f"Ciphertext read from '{init_file}' ({len(iv_c_text)} bytes), 16-byte IV extracted"
        )

        cipher = Cipher(algorithm(key), modes.CBC(iv))
        decryptor = cipher.decryptor()
        dc_text = decryptor.update(c_text) + decryptor.finalize()

        unpadder = padding.ANSIX923(128).unpadder()
        unpadded_dc_text = unpadder.update(dc_text) + unpadder.finalize()
        logger.info(
            f"File '{init_file}' decrypted using {algorithm.__name__} ({len(unpadded_dc_text)} bytes)"
        )
        return unpadded_dc_text
    except FileNotFoundError:
        logger.error(f"Uvinsk( Ciphertext file for decryption not found: {init_file}")
        raise FileNotFoundError(f"Не удалось открыть файл {init_file}, увы")


def encrypt_data_camellia(init_file: str, key: bytes) -> bytes:
    return encrypt_data(init_file, key, algorithms.Camellia)


def encrypt_data_aes(init_file: str, key: bytes) -> bytes:
    return encrypt_data(init_file, key, algorithms.AES)


def decrypt_data_camellia(init_file: str, key: bytes) -> bytes:
    return decrypt_data(init_file, key, algorithms.Camellia)


def decrypt_data_aes(init_file: str, key: bytes) -> bytes:
    return decrypt_data(init_file, key, algorithms.AES)

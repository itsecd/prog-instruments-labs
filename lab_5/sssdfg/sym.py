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
            "Plaintext from {} padded with ANSIX923 ({} -> {} bytes)",
            init_file,
            len(text),
            len(padded_text),
        )

        iv = os.urandom(16)
        cipher = Cipher(algorithm(key), modes.CBC(iv))
        encryptor = cipher.encryptor()
        c_text = encryptor.update(padded_text) + encryptor.finalize()
        result = iv + c_text
        logger.info(
            "File '{}' encrypted using {} ({} bytes)",
            init_file,
            algorithm.__name__,
            len(result),
        )
        return result
    except FileNotFoundError:
        logger.error("Uvinsk( Input file for encryption not found: '{}'", init_file)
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
            "Ciphertext read from '{}' ({} bytes), 16-byte IV extracted",
            init_file,
            len(iv_c_text),
        )

        cipher = Cipher(algorithm(key), modes.CBC(iv))
        decryptor = cipher.decryptor()
        dc_text = decryptor.update(c_text) + decryptor.finalize()

        unpadder = padding.ANSIX923(128).unpadder()
        unpadded_dc_text = unpadder.update(dc_text) + unpadder.finalize()
        logger.info(
            "File '{}' decrypted using {} ({} bytes)",
            init_file,
            algorithm.__name__,
            len(unpadded_dc_text),
        )
        return unpadded_dc_text
    except FileNotFoundError:
        logger.error("Uvinsk( Ciphertext file for decryption not found: {}", init_file)
        raise FileNotFoundError(f"Не удалось открыть файл {init_file}, увы")


def encrypt_data_camellia(init_file: str, key: bytes) -> bytes:
    return encrypt_data(init_file, key, algorithms.Camellia)


def encrypt_data_aes(init_file: str, key: bytes) -> bytes:
    return encrypt_data(init_file, key, algorithms.AES)


def decrypt_data_camellia(init_file: str, key: bytes) -> bytes:
    return decrypt_data(init_file, key, algorithms.Camellia)


def decrypt_data_aes(init_file: str, key: bytes) -> bytes:
    return decrypt_data(init_file, key, algorithms.AES)

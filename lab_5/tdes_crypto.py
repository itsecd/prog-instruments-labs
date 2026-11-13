import logging
import os
import time

from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
from cryptography.hazmat.primitives import padding as symmetric_padding
from cryptography.hazmat.primitives.ciphers import Cipher, modes

from io_utils import load_blob, dump_blob

logger = logging.getLogger(__name__)


def make_3des_key(key_size: int) -> bytes:
    """
    Генерирует ключ 3DES.

    :param key_size: длина ключа в битах, 64, 128 или 192
    :return: ключ 3DES
    """
    if key_size not in (64, 128, 192):
        logger.error("Недопустимая длина ключа 3DES: %s бит", key_size)
        raise ValueError("Длина ключа 3DES должна быть 64, 128 или 192 бит.")

    if key_size == 64:
        logger.warning(
            "Ключ 3DES длиной 64 бита равносилен обычному DES и небезопасен"
        )

    logger.info("Сгенерирован ключ 3DES длиной %d бит", key_size)
    return os.urandom(key_size // 8)


def encrypt_file_3des(input_file_path: str, output_file_path: str, key: bytes) -> None:
    """
    Шифрует файл алгоритмом 3DES-CBC.

    :param input_file_path: путь к исходному файлу
    :param output_file_path: путь для сохранения зашифрованного файла
    :param key: ключ 3DES
    :return: None
    """
    started = time.perf_counter()
    plaintext = load_blob(input_file_path)
    if not plaintext:
        logger.warning("Файл %s пуст, будет зашифрован только паддинг", input_file_path)

    padder = symmetric_padding.PKCS7(64).padder()
    padded_plaintext = padder.update(plaintext) + padder.finalize()

    iv = os.urandom(8)
    cipher = Cipher(TripleDES(key), modes.CBC(iv))

    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(padded_plaintext) + encryptor.finalize()

    dump_blob(output_file_path, iv + ciphertext)
    logger.info(
        "Файл %s зашифрован в %s: %d -> %d байт за %.3f с",
        input_file_path,
        output_file_path,
        len(plaintext),
        len(iv) + len(ciphertext),
        time.perf_counter() - started,
    )


def decrypt_file_3des(input_file_path: str, output_file_path: str, key: bytes) -> None:
    """
    Дешифрует файл алгоритмом 3DES-CBC.

    :param input_file_path: путь к зашифрованному файлу
    :param output_file_path: путь для сохранения расшифрованного файла
    :param key: ключ 3DES
    :return: None
    """
    started = time.perf_counter()
    encrypted_data = load_blob(input_file_path)

    iv = encrypted_data[:8]
    ciphertext = encrypted_data[8:]
    if not ciphertext or len(ciphertext) % 8 != 0:
        logger.error(
            "Длина шифртекста в %s (%d байт) не кратна блоку 3DES",
            input_file_path,
            len(ciphertext),
        )
        raise ValueError(f"Файл {input_file_path} повреждён или не зашифрован.")

    cipher = Cipher(TripleDES(key), modes.CBC(iv))
    decryptor = cipher.decryptor()
    padded_plaintext = decryptor.update(ciphertext) + decryptor.finalize()

    unpadder = symmetric_padding.PKCS7(64).unpadder()
    try:
        plaintext = unpadder.update(padded_plaintext) + unpadder.finalize()
    except ValueError as error:
        logger.error(
            "Неверный паддинг после расшифровки %s: скорее всего, не тот ключ",
            input_file_path,
        )
        raise ValueError("Не удалось расшифровать файл: неверный ключ.") from error

    dump_blob(output_file_path, plaintext)
    logger.info(
        "Файл %s расшифрован в %s: %d байт за %.3f с",
        input_file_path,
        output_file_path,
        len(plaintext),
        time.perf_counter() - started,
    )

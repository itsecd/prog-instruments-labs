import logging
import os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding as sym_padding

logger = logging.getLogger(__name__)


def encrypt_text(text: str, key: bytes) -> bytes:
    """
    Шифровка текста алгоритмом CAST5

    принимает:
        text: Исходный текст для шифрования
        key: Симметричный ключ

    возвращает:
        bytes: Зашифрованные данные
    """
    data = text.encode('utf-8')
    logger.debug(
        "Начало шифрования CAST5-CBC: исходные данные %d байт, ключ %d бит",
        len(data),
        len(key) * 8,
    )
    padder = sym_padding.PKCS7(64).padder()
    padded_data = padder.update(data) + padder.finalize()

    iv = os.urandom(8)
    cipher = Cipher(algorithms.CAST5(key), modes.CBC(iv))
    encryptor = cipher.encryptor()

    ciphertext = encryptor.update(padded_data) + encryptor.finalize()
    result = iv + ciphertext
    logger.info("Текст успешно зашифрован алгоритмом CAST5 (%d байт с IV)", len(result))
    return result


def decrypt_text(encrypt_text: bytes, key: bytes) -> str:
    """
    Дешифрование данных алгоритмом CAST5

    принимает:
        encrypt_text: Зашифрованные данные
        key: Симметричный ключ

    возвращает:
        str: Расшифрованный текст
    """
    if len(encrypt_text) <= 8:
        logger.error(
            "Некорректный размер шифртекста (%d байт): недостаточно данных для IV и блока CAST5",
            len(encrypt_text),
        )
        raise ValueError("Некорректный размер зашифрованных данных")

    logger.debug("Начало дешифрования CAST5-CBC: получено %d байт", len(encrypt_text))
    iv = encrypt_text[:8]
    ciphertext = encrypt_text[8:]

    try:
        cipher = Cipher(algorithms.CAST5(key), modes.CBC(iv))
        decryptor = cipher.decryptor()
        padded_data = decryptor.update(ciphertext) + decryptor.finalize()

        unpadder = sym_padding.PKCS7(64).unpadder()
        data = unpadder.update(padded_data) + unpadder.finalize()
        decoded = data.decode('utf-8')
    except Exception as e:
        logger.error("Ошибка дешифрования CAST5 (неверный ключ или повреждённые данные): %s", e)
        raise

    logger.info("Данные успешно расшифрованы алгоритмом CAST5 (%d символов)", len(decoded))
    return decoded
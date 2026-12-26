import os

from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from file_io import read_bytes, write_bytes
from key_utils import BLOCK_BITS, BLOCK_BYTES, restore_aes_key, validate_aes_key


def text_encrypt(text: bytes, key: bytes) -> bytes:
    """
    Шифрование данных симметричным алгоритмом AES-CBC.
    :param text: исходные данные для шифрования в виде байтов
    :param key: симметричный AES-ключ
    :return: зашифрованные данные в виде байтов; в начале результата сохраняется IV
    """

    validate_aes_key(key)
    padder = sym_padding.ANSIX923(BLOCK_BITS).padder()
    iv = os.urandom(BLOCK_BYTES)
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    encryptor = cipher.encryptor()
    padded_text = padder.update(text) + padder.finalize()
    ciphertext = iv + encryptor.update(padded_text) + encryptor.finalize()
    return ciphertext


def run_scenario2(
    txt_path: str, prv_asym_key_path: str, enc_key_path: str, enc_txt_path: str
) -> None:
    """
    Запуск сценария шифрования данных.
    :param txt_path: путь к исходному текстовому файлу
    :param prv_asym_key_path: путь к закрытому RSA-ключу
    :param enc_key_path: путь к файлу с зашифрованным симметричным AES-ключом
    :param enc_txt_path: путь для сохранения зашифрованного текстового файла
    :return: не возвращается
    """

    decrypted_key = restore_aes_key(prv_asym_key_path, enc_key_path)
    text = read_bytes(txt_path)
    enc_txt = text_encrypt(text, decrypted_key)
    write_bytes(enc_txt_path, enc_txt)
    print(f"Scenario 2 completed. Text from {txt_path} encrypted and saved to {enc_txt_path}.")

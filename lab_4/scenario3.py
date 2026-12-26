from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from key_utils import BLOCK_BITS, BLOCK_BYTES, restore_aes_key, validate_aes_key


def load_ciphertext(path: str) -> bytes:
    """
    Чтение зашифрованного текста из файла.
    :param path: путь к файлу с зашифрованным текстом
    :return: зашифрованный текст в виде байтов
    """

    with open(path, "rb") as f:
        enc_txt = f.read()
    return enc_txt


def text_decrypt(enc_txt: bytes, key: bytes) -> bytes:
    """
    Дешифрование данных симметричным алгоритмом AES-CBC.
    :param enc_txt: зашифрованные данные в виде байтов; первые 16 байт содержат IV
    :param key: симметричный AES-ключ
    :return: расшифрованные данные в виде байтов
    """

    if len(enc_txt) < BLOCK_BYTES:
        raise ValueError("Ciphertext is too short to contain IV")
    validate_aes_key(key)
    iv = enc_txt[:BLOCK_BYTES]
    ciphertext = enc_txt[BLOCK_BYTES:]
    if not ciphertext or len(ciphertext) % BLOCK_BYTES != 0:
        raise ValueError("Invalid ciphertext length")
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    decryptor = cipher.decryptor()
    unpadder = sym_padding.ANSIX923(BLOCK_BITS).unpadder()
    padded_text = decryptor.update(ciphertext) + decryptor.finalize()
    text = unpadder.update(padded_text) + unpadder.finalize()
    return text


def save_decrypted_text(text: bytes, path: str) -> None:
    """
    Сохранение расшифрованных данных в файл.
    :param text: расшифрованные данные в виде байтов
    :param path: путь для сохранения расшифрованных данных
    :return: не возвращается
    """

    with open(path, "wb") as out:
        out.write(text)


def run_scenario3(
    enc_txt_path: str, prv_asym_key_path: str, enc_key_path: str, dec_txt_path: str
) -> None:
    """
    Запуск сценария дешифрования данных.
    :param enc_txt_path: путь к зашифрованному текстовому файлу
    :param prv_asym_key_path: путь к закрытому RSA-ключу
    :param enc_key_path: путь к файлу с зашифрованным симметричным AES-ключом
    :param dec_txt_path: путь для сохранения расшифрованного текстового файла
    :return: не возвращается
    """

    enc_txt = load_ciphertext(enc_txt_path)
    decrypted_key = restore_aes_key(prv_asym_key_path, enc_key_path)
    decrypted_text = text_decrypt(enc_txt, decrypted_key)
    save_decrypted_text(decrypted_text, dec_txt_path)
    print(
        f"Scenario 3 completed.Encrypted from {enc_txt_path} decrypted and saved to {dec_txt_path}."
    )

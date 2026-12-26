from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from file_io import read_bytes, write_bytes
from key_utils import BLOCK_BITS, BLOCK_BYTES, restore_aes_key, validate_aes_key


def text_decrypt(enc_txt: bytes, key: bytes) -> bytes:
    """Извлекает IV, расшифровывает данные AES-CBC и снимает дополнение."""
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
    return unpadder.update(padded_text) + unpadder.finalize()


def run_scenario3(
    enc_txt_path: str, prv_asym_key_path: str, enc_key_path: str, dec_txt_path: str
) -> None:
    """Расшифровывает файл и сохраняет исходные данные."""
    enc_txt = read_bytes(enc_txt_path)
    decrypted_key = restore_aes_key(prv_asym_key_path, enc_key_path)
    decrypted_text = text_decrypt(enc_txt, decrypted_key)
    write_bytes(dec_txt_path, decrypted_text)
    print(
        f"Scenario 3 completed.Encrypted from {enc_txt_path} decrypted "
        f"and saved to {dec_txt_path}."
    )

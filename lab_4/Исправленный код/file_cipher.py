"""File encryption/decryption using the project's legacy TripleDES-CBC format."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from cryptography.hazmat.primitives.ciphers import Cipher, modes
from cryptography.hazmat.primitives.padding import PKCS7

try:
    # The current cryptography API keeps legacy ciphers in the decrepit namespace.
    from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
except ImportError:  # Compatibility with older cryptography releases.
    from cryptography.hazmat.primitives.ciphers.algorithms import TripleDES

logger = logging.getLogger(__name__)

BLOCK_SIZE_BITS = 64
BLOCK_SIZE_BYTES = BLOCK_SIZE_BITS // 8
VALID_KEY_LENGTHS = {8, 16, 24}


def _normalize_3des_key(key: bytes) -> bytes:
    """Expand legacy 64/128-bit keys to the 192-bit TripleDES API form.

    This preserves the historical DES / two-key TripleDES keying options while
    avoiding deprecated short-key constructor calls in recent cryptography versions.
    """
    if len(key) == 8:
        return key * 3
    if len(key) == 16:
        return key + key[:8]
    if len(key) == 24:
        return key
    raise ValueError("The session key must contain 8, 16 or 24 bytes")


def encrypt_file(input_path: Path, output_path: Path, key: bytes) -> None:
    """Encrypt a file and write IV || ciphertext, matching the old file format."""
    plaintext = input_path.read_bytes()
    normalized_key = _normalize_3des_key(key)
    iv = os.urandom(BLOCK_SIZE_BYTES)

    padder = PKCS7(BLOCK_SIZE_BITS).padder()
    padded_plaintext = padder.update(plaintext) + padder.finalize()

    cipher = Cipher(TripleDES(normalized_key), modes.CBC(iv))
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(padded_plaintext) + encryptor.finalize()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(iv + ciphertext)
    logger.info("File encrypted: %s -> %s", input_path, output_path)


def decrypt_file(input_path: Path, output_path: Path, key: bytes) -> None:
    """Decrypt a file in the legacy IV || ciphertext format."""
    encrypted_data = input_path.read_bytes()

    if len(encrypted_data) < 2 * BLOCK_SIZE_BYTES:
        raise ValueError("Encrypted file is too short or has an invalid format")

    iv = encrypted_data[:BLOCK_SIZE_BYTES]
    ciphertext = encrypted_data[BLOCK_SIZE_BYTES:]
    if len(ciphertext) % BLOCK_SIZE_BYTES != 0:
        raise ValueError("Ciphertext length must be a multiple of the 3DES block size")

    normalized_key = _normalize_3des_key(key)
    cipher = Cipher(TripleDES(normalized_key), modes.CBC(iv))
    decryptor = cipher.decryptor()
    padded_plaintext = decryptor.update(ciphertext) + decryptor.finalize()

    unpadder = PKCS7(BLOCK_SIZE_BITS).unpadder()
    try:
        plaintext = unpadder.update(padded_plaintext) + unpadder.finalize()
    except ValueError as exc:
        raise ValueError("Decryption failed: incorrect key or corrupted file") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(plaintext)
    logger.info("File decrypted: %s -> %s", input_path, output_path)

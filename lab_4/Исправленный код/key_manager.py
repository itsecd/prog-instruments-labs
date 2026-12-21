"""Generation, storage and wrapping of symmetric and RSA keys."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.serialization import (
    load_pem_private_key,
    load_pem_public_key,
)

from config import AppConfig, UserKeyPaths

logger = logging.getLogger(__name__)

SUPPORTED_3DES_KEY_SIZES = {8, 16, 24}
RSA_KEY_SIZE = 2048


def _ensure_parent_directory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def generate_session_key(key_size_bytes: int, output_path: Path) -> None:
    """Generate and save a random TripleDES session key."""
    if key_size_bytes not in SUPPORTED_3DES_KEY_SIZES:
        raise ValueError("TripleDES key size must be 8, 16 or 24 bytes")

    _ensure_parent_directory(output_path)
    output_path.write_bytes(os.urandom(key_size_bytes))
    logger.info("Session key generated: %s", output_path)


def generate_rsa_key_pair(paths: UserKeyPaths, username: str) -> None:
    """Generate an RSA key pair and save it in PEM format."""
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=RSA_KEY_SIZE,
    )
    public_key = private_key.public_key()

    _ensure_parent_directory(paths.private)
    _ensure_parent_directory(paths.public)

    paths.private.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    paths.public.write_bytes(
        public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )

    # On POSIX, restrict private-key file permissions to the current user.
    if os.name == "posix":
        paths.private.chmod(0o600)

    logger.info("RSA key pair generated for user '%s'", username)


def load_public_key(path: Path):
    return load_pem_public_key(path.read_bytes())


def load_private_key(path: Path):
    return load_pem_private_key(path.read_bytes(), password=None)


def encrypt_session_key_for_user(config: AppConfig, username: str) -> None:
    """Encrypt the shared session key with the selected user's public key."""
    try:
        user_paths = config.users[username]
    except KeyError as exc:
        raise ValueError(f"User '{username}' is not configured") from exc

    session_key = config.symmetric_key.read_bytes()
    public_key = load_public_key(user_paths.public)
    encrypted_key = public_key.encrypt(
        session_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )

    output_path = config.encrypted_session_key_path(username)
    _ensure_parent_directory(output_path)
    output_path.write_bytes(encrypted_key)
    logger.info("Session key encrypted for user '%s'", username)


def decrypt_session_key_for_user(config: AppConfig, username: str) -> bytes:
    """Decrypt the selected user's copy of the session key."""
    try:
        user_paths = config.users[username]
    except KeyError as exc:
        raise ValueError(f"User '{username}' is not configured") from exc

    encrypted_key_path = config.encrypted_session_key_path(username)
    encrypted_key = encrypted_key_path.read_bytes()
    private_key = load_private_key(user_paths.private)

    return private_key.decrypt(
        encrypted_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )

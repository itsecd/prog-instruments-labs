"""Command-line interface and orchestration of the three application scenarios."""

from __future__ import annotations

import logging
from pathlib import Path

from config import AppConfig, ConfigurationError, load_config
from file_cipher import decrypt_file, encrypt_file
from key_manager import (
    decrypt_session_key_for_user,
    encrypt_session_key_for_user,
    generate_rsa_key_pair,
    generate_session_key,
)

logger = logging.getLogger(__name__)
VALID_KEY_SIZES_BITS = {64, 128, 192}


def _configure_logging() -> None:
    """Configure application logging once, when the CLI starts."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler("application.log", mode="a", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def _read_key_size() -> int:
    while True:
        raw_value = input("Please, enter key size (64, 128, 192 bits): ").strip()
        try:
            key_size_bits = int(raw_value)
        except ValueError:
            print("Error: please enter a valid number")
            continue

        if key_size_bits in VALID_KEY_SIZES_BITS:
            return key_size_bits // 8
        print("Error: please enter 64, 128, or 192")


def _read_username(config: AppConfig, prompt: str) -> str | None:
    username = input(prompt).strip()
    if username not in config.users:
        print(f"Error: user '{username}' is not configured")
        return None
    return username


def _run_key_generation(config: AppConfig) -> None:
    key_size_bytes = _read_key_size()
    generate_session_key(key_size_bytes, config.symmetric_key)

    for username, key_paths in config.users.items():
        print(f"\n--- Generating keys for {username} ---")
        generate_rsa_key_pair(key_paths, username)
        encrypt_session_key_for_user(config, username)

    print("\nFirst scenario is completed for all users.")


def _run_encryption(config: AppConfig) -> None:
    username = _read_username(
        config,
        "User name (whose private key will be used, Bob for example): ",
    )
    if username is None:
        return

    session_key = decrypt_session_key_for_user(config, username)
    encrypt_file(config.files.source, config.files.encrypted, session_key)
    print("Second scenario is completed.")


def _run_decryption(config: AppConfig) -> None:
    username = _read_username(
        config,
        "User name (whose private key will be used, Alice for example): ",
    )
    if username is None:
        return

    session_key = decrypt_session_key_for_user(config, username)
    decrypt_file(config.files.encrypted, config.files.decrypted, session_key)
    print("Third scenario is completed.")


def _run_scenario(action, error_message: str) -> None:
    """Keep operation errors inside the CLI boundary and log their tracebacks."""
    try:
        action()
    except Exception as exc:  # CLI boundary: report failures without terminating the menu.
        logger.exception("%s", error_message)
        print(f"{error_message}: {exc}")


def run(config_path: str | Path = "settings.json") -> None:
    _configure_logging()

    try:
        config = load_config(config_path)
    except ConfigurationError as exc:
        logger.error("Unable to load application configuration: %s", exc)
        print(f"Configuration error: {exc}")
        return

    while True:
        print("\n--- Hybrid cryptosystem ---")
        print("1. Key generation (first scenario)")
        print("2. Data encryption (second scenario)")
        print("3. Data decryption (third scenario)")
        print("0. Exit")

        choice = input("Choose the scenario: ").strip()

        if choice == "1":
            _run_scenario(lambda: _run_key_generation(config), "Error during key generation")
        elif choice == "2":
            _run_scenario(lambda: _run_encryption(config), "Error during encryption")
        elif choice == "3":
            _run_scenario(lambda: _run_decryption(config), "Error during decryption")
        elif choice == "0":
            print("Exit...")
            break
        else:
            print("Wrong mode, enter again.")


def main() -> None:
    run()

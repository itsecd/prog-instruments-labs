"""
Сценарий нагрузки для профилирования.
Многократно вызывает чтение настроек, чтение и парсинг ключей, шифрование/дешифрование.
"""

import json
import os
import time
from pathlib import Path

from file_manager import FileManager
from asymmetric_cipher import AsymmetricCipher
from symmetric_cipher import SymmetricCipher
from key_generator import KeyGenerator


def prepare_files():
    """Создаёт settings.json, входной файл и ключи."""
    settings = {
        "initial_file": "data/input.txt",
        "encrypted_file": "data/encrypted.bin",
        "decrypted_file": "data/decrypted.txt",
        "symmetric_key": "keys/seed_key.bin",
        "public_key": "keys/public.pem",
        "private_key": "keys/private.pem",
        "symmetric_key_size": 16,
        "rsa_public_exponent": 65537,
        "rsa_key_size": 2048,
        "seed_block_size": 128,
        "seed_key_size": 16
    }
    if not os.path.exists("settings.json"):
        with open("settings.json", "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=4)

    Path("data").mkdir(exist_ok=True)
    with open("data/input.txt", "wb") as f:
        f.write(b"Hello, profiling! " * 10000)

    if not os.path.exists("keys/private.pem"):
        KeyGenerator.generate(settings, lambda m: None)
    return settings


def run_scenario(iterations: int = 200):
    settings = prepare_files()

    # 1. Многократное чтение JSON-настроек
    for _ in range(iterations):
        FileManager.load_json("settings.json")

    # 2. Многократное чтение и парсинг публичного/приватного ключа + RSA
    payload = b"secret message"
    for _ in range(iterations):
        enc = AsymmetricCipher.encrypt(payload, Path(settings["public_key"]))
        dec = AsymmetricCipher.decrypt(enc, Path(settings["private_key"]))
        assert dec == payload

    # 3. Симметричное шифрование
    symmetric_key = os.urandom(settings["symmetric_key_size"])
    data = b"A" * 1024 * 1024  # 1 MB
    for _ in range(20):
        enc = SymmetricCipher.encrypt(
            data, symmetric_key,
            settings["seed_block_size"],
            settings["seed_key_size"]
        )
        SymmetricCipher.decrypt(
            enc, symmetric_key,
            settings["seed_block_size"],
            settings["seed_key_size"]
        )


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_scenario()
    t1 = time.perf_counter()
    print(f"Total time: {t1 - t0:.4f} s")
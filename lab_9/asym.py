from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.serialization import (
    load_pem_private_key,
    load_pem_public_key,
)

import util


HASH_ALGORITHMS = {
    "sha256": hashes.SHA256,
    "sha384": hashes.SHA384,
    "sha512": hashes.SHA512,
}


def _get_hash_algorithm(name: str) -> hashes.HashAlgorithm:
    algo_cls = HASH_ALGORITHMS.get(name.lower())
    if algo_cls is None:
        supported = ", ".join(sorted(HASH_ALGORITHMS))
        raise ValueError(
            f"Неподдерживаемый алгоритм хеширования '{name}'. Доступные: {supported}"
        )
    return algo_cls()


def encrypt_with_public_key(
    text: bytes,
    public_key_path: str,
    hash_algorithm: str = "sha256",
) -> bytes:
    """
    Шифрует бинарные данные с помощью открытого ключа RSA.
    Принимает:
        text - открытый текст для шифрования
        public_key_path - путь до файла с открытым ключом RSA
        hash_algorithm - имя алгоритма хеширования (sha256, sha384, sha512)
    Возвращает зашифрованные данные.
    """
    try:
        hash_algo = _get_hash_algorithm(hash_algorithm)
        public_bytes = util.read_file(public_key_path)
        public_key = load_pem_public_key(public_bytes)
        c_text = public_key.encrypt(
            text,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hash_algo),
                algorithm=hash_algo,
                label=None,
            ),
        )
        return c_text
    except FileNotFoundError:
        raise FileNotFoundError(f"Не удалось открыть файл {public_key_path}, увы")


def decrypt_with_private_key(
    c_text: bytes,
    secret_key_path: str,
    hash_algorithm: str = "sha256",
) -> bytes:
    """
    Расшифровывает бинарные данные с помощью закрытого ключа RSA.
    Принимает:
        с_text - шифротекст для расшифровывания
        secret_key_path - путь до файла с заткрытым ключом RSA
        hash_algorithm - имя алгоритма хеширования (sha256, sha384, sha512)
    Возвращает расшифрованные данные.
    """
    try:
        hash_algo = _get_hash_algorithm(hash_algorithm)
        private_bytes = util.read_file(secret_key_path)
        private_key = load_pem_private_key(
            private_bytes,
            password=None,
        )
        dc_text = private_key.decrypt(
            c_text,
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hash_algo),
                algorithm=hash_algo,
                label=None,
            ),
        )
        return dc_text
    except FileNotFoundError:
        raise FileNotFoundError(f"Не удалось открыть файл {secret_key_path}, увы")

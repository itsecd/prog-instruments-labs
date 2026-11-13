import logging
import time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding as asymmetric_padding
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from io_utils import load_blob, dump_blob

logger = logging.getLogger(__name__)

RSA_KEY_SIZE = 2048
RSA_PUBLIC_EXPONENT = 65537


def make_rsa_keys() -> tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]:
    """
    Генерирует пару RSA-ключей.

    :return: закрытый и открытый RSA-ключи
    """
    started = time.perf_counter()
    private_key = rsa.generate_private_key(
        public_exponent=RSA_PUBLIC_EXPONENT, key_size=RSA_KEY_SIZE
    )
    public_key = private_key.public_key()

    logger.info(
        "Сгенерирована пара ключей RSA-%d за %.2f с",
        RSA_KEY_SIZE,
        time.perf_counter() - started,
    )
    return private_key, public_key


def dump_private_key(private_key: rsa.RSAPrivateKey, private_key_path: str) -> None:
    """
    Сохраняет закрытый RSA-ключ.

    :param private_key: закрытый RSA-ключ
    :param private_key_path: путь для сохранения закрытого ключа
    :return: None
    """
    key_data = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    dump_blob(private_key_path, key_data)
    logger.warning(
        "Закрытый ключ сохранён в %s без пароля, храните файл в безопасном месте",
        private_key_path,
    )


def dump_public_key(public_key: rsa.RSAPublicKey, public_key_path: str) -> None:
    """
    Сохраняет открытый RSA-ключ.

    :param public_key: открытый RSA-ключ
    :param public_key_path: путь для сохранения открытого ключа
    :return: None
    """
    key_data = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    dump_blob(public_key_path, key_data)
    logger.info("Открытый ключ сохранён в %s", public_key_path)


def read_private_key(private_key_path: str) -> rsa.RSAPrivateKey:
    """
    Загружает закрытый RSA-ключ.

    :param private_key_path: путь к закрытому RSA-ключу
    :return: закрытый RSA-ключ
    """
    try:
        key_data = load_blob(private_key_path)
        private_key = load_pem_private_key(key_data, password=None)
    except ValueError as error:
        logger.error("Файл %s не содержит корректный PEM-ключ", private_key_path)
        raise ValueError("Не удалось прочитать закрытый RSA-ключ.") from error

    logger.info(
        "Загружен закрытый ключ RSA-%d из %s",
        private_key.key_size,
        private_key_path,
    )
    return private_key


def wrap_key(key: bytes, public_key: rsa.RSAPublicKey) -> bytes:
    """
    Шифрует симметричный ключ открытым RSA-ключом.

    :param key: симметричный ключ
    :param public_key: открытый RSA-ключ
    :return: зашифрованный симметричный ключ
    """
    encrypted_key = public_key.encrypt(
        key,
        asymmetric_padding.OAEP(
            mgf=asymmetric_padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    # Сам ключ в журнал не пишем, только его длину.
    logger.debug(
        "Ключ длиной %d байт зашифрован RSA-OAEP, результат %d байт",
        len(key),
        len(encrypted_key),
    )
    return encrypted_key


def unwrap_key(encrypted_key: bytes, private_key: rsa.RSAPrivateKey) -> bytes:
    """
    Расшифровывает симметричный ключ закрытым RSA-ключом.

    :param encrypted_key: зашифрованный симметричный ключ
    :param private_key: закрытый RSA-ключ
    :return: симметричный ключ
    """
    try:
        key = private_key.decrypt(
            encrypted_key,
            asymmetric_padding.OAEP(
                mgf=asymmetric_padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None,
            ),
        )
    except ValueError as error:
        logger.error(
            "Не удалось расшифровать ключ 3DES: закрытый ключ не подходит "
            "или файл ключа повреждён"
        )
        raise ValueError("Не удалось расшифровать симметричный ключ.") from error

    logger.debug("Ключ 3DES расшифрован, длина %d байт", len(key))
    return key

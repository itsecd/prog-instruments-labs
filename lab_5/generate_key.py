import logging
import os
from cryptography.hazmat.primitives.asymmetric import rsa

logger = logging.getLogger(__name__)


def generating_symmetric_key(size: int) -> bytes:
    """
    Генерирование ключа для симметричного алгоритма
    """
    logger.debug("Генерация симметричного ключа CAST5 длиной %d байт (%d бит)", size, size * 8)
    key = os.urandom(size)
    logger.info("Симметричный ключ CAST5 (%d бит) сгенерирован", size * 8)
    return key


def generating_asymmetric_key() -> tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]:
    """
    Генерирование ключей для асимметричного алгоритма
    """
    logger.info("Генерация пары ключей RSA (2048 бит)")
    keys = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_key = keys
    public_key = keys.public_key()
    logger.debug("Пара ключей RSA-2048 успешно создана")
    return private_key, public_key

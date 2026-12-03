import logging
from time import perf_counter


from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa, padding as asymmetric_padding
from cryptography.hazmat.primitives import serialization

from management import load_settings, write_in_file_pem, read_pem_file


logger = logging.getLogger("hybrid_crypto.asymmetric_encryption")

def generate_rsa_keys(settings_file : str = "settings.json")->tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]:
    """
    Генерирует пару RSA ключей (открытый и закрытый)
    :param settings_file: Путь к файлу настроек
    :return: Пара RSA ключей (открытый и закрытый)
    """
    logger.debug("RSA key generation started")

    start_time = perf_counter()

    try:
        settings, error = load_settings(settings_file)

        if error is not None:
            raise ValueError("Invalid application settings")

        private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=int(settings["rsa_key_size"]),
        )
        public_key = private_key.public_key()

        duration_ms = (perf_counter() - start_time) * 1000

        logger.info(
            "RSA key pair generated: key_size=%d duration_ms=%.2f",
            private_key.key_size,
            duration_ms,
        )

        return private_key, public_key

    except Exception as error:
        logger.error(
            "RSA key generation failed: error_type=%s",
            type(error).__name__,
        )
        raise


def serialize_rsa_private_key(private_key : rsa.RSAPrivateKey, path : str)->bool:
    """
    Сериализует закрытый RSA ключ в PEM-файл
    :param private_key: Закрытый RSA ключ
    :param path: Путь для закрытого RSA ключа
    :return: Успешно ли прошла сериализация: да или нет
    """
    logger.debug("RSA private key serialization started")

    try:
        pem = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption()
        )
        write_in_file_pem(path, pem)
        logger.info("RSA private key saved successfully")
        return True
    except Exception as error:
        logger.error(
            "RSA private key serialization failed: error_type=%s",
            type(error).__name__,
        )
        return False


def serialize_rsa_public_key(public_key : rsa.RSAPublicKey, path : str)->bool:
    """
    Сериализует открытый RSA ключ в PEM-файл
    :param public_key: Открытый RSA ключ
    :param path: Путь для открытого RSA ключа
    :return: Успешно ли прошла сериализация: да или нет
    """
    logger.debug("RSA public key serialization started")

    try:
        pem = public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        )
        write_in_file_pem(path, pem)
        logger.info("RSA public key saved successfully")
        return True
    except Exception as error:
        logger.error(
            "RSA public key serialization failed: error_type=%s",
            type(error).__name__,
        )
        return False


def deserialize_rsa_private_key(path : str)->rsa.RSAPrivateKey | None:
    """
    Десериализует закрытый RSA ключ из PEM-файла
    :param path: Путь к PEM-файлу закрытого RSA ключа
    :return: Закрытый RSA ключ
    """
    logger.debug("RSA private key deserialization started")
    try:
        private_key = read_pem_file(path)
        logger.debug("RSA private key loaded successfully")
        return private_key
    except FileNotFoundError:
        logger.error("RSA private key loading failed: file not found")
        return None
    except ValueError:
        logger.error("RSA private key loading failed: invalid PEM format")
        return None
    except Exception as error:
        logger.error(
            "RSA private key loading failed: error_type=%s",
            type(error).__name__,
        )
        return None


def deserialize_rsa_public_key(path : str)->rsa.RSAPublicKey | None:
    """
    Десериализует открытый RSA ключ из PEM-файла
    :param path: Путь к PEM-файлу открытого RSA ключа
    :return: Открытый RSA ключ
    """
    logger.debug("RSA public key deserialization started")
    try:
        public_key = read_pem_file(path, public=True)
        logger.debug("RSA public key loaded successfully")
        return public_key
    except FileNotFoundError:
        logger.error("RSA public key loading failed: file not found")
        return None
    except ValueError:
        logger.error("RSA public key loading failed: invalid PEM format")
        return None
    except Exception as error:
        logger.error(
            "RSA public key loading failed: error_type=%s",
            type(error).__name__,
        )
        return None


def encrypt_symmetric_key_rsa(symmetric_key : bytes, public_key : rsa.RSAPublicKey)->bytes | None:
    """
    Шифрует симметричный ключ с использованием открытого RSA ключа с паддингом OAEP
    :param symmetric_key: Симметричный ключ, который будет зашифрован RSA-открытым ключом
    :param public_key: Открытый RSA ключ
    :return: Зашифрованный симметричный ключ
    """
    logger.debug("RSA encryption of symmetric key started")
    try:
        encrypted_key = public_key.encrypt(
            symmetric_key,
            asymmetric_padding.OAEP(
                mgf=asymmetric_padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None
            )
        )
        logger.info("Symmetric key encrypted successfully using RSA")
        return encrypted_key
    except Exception as error:
        logger.error(
            "RSA encryption of symmetric key failed: error_type=%s",
            type(error).__name__,
        )
        return None


def decrypt_symmetric_key_rsa(encrypted_symmetric_key : bytes, private_key : rsa.RSAPrivateKey)->bytes | None:
    """
    Расшифровывает RSA-зашифрованный симметричный ключ с использованием закрытого RSA ключа с паддингом OAEP
    :param encrypted_symmetric_key: RSA-зашифрованный симметричный ключ
    :param private_key: Закрытый RSA ключ
    :return: Расшифрованный симметричный ключ
    """
    logger.debug("RSA decryption of symmetric key started")
    try:
        decrypted_key = private_key.decrypt(
            encrypted_symmetric_key,
            asymmetric_padding.OAEP(
                mgf=asymmetric_padding.MGF1(algorithm=hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None
            )
        )
        logger.info("Symmetric key decrypted successfully using RSA")
        return decrypted_key
    except ValueError:
        logger.error(
            "RSA decryption of symmetric key failed: "
            "invalid private key or encrypted data"
        )
        return None
    except Exception as error:
        logger.error(
            "RSA decryption of symmetric key failed: error_type=%s",
            type(error).__name__,
        )
        return None
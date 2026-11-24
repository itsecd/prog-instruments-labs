import logging
import os
from time import perf_counter

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from management import load_settings, read_and_write_in_file

logger = logging.getLogger("hybrid_crypto.symmetric_encryption")

def generate_seed_key(settings_file : str = "settings.json")->bytes:
    """
    Генерирует случайный 128-битный симметричный SEED ключ
    :param settings_file: Путь к файлу настроек
    :return: 128-битный симметричный SEED ключ
    """
    logger.debug("SEED key generation started")

    try:
        settings, error = load_settings(settings_file)

        if error is not None or settings is None:
            raise ValueError("Invalid application settings")

        key = os.urandom(int(settings["seed_key_length"]))

        logger.info(
            "SEED key generated successfully: key_size=%d",
            len(key) * 8,
        )

        return key

    except Exception as error:
        logger.error(
            "SEED key generation failed: error_type=%s",
            type(error).__name__,
        )
        raise


def encrypt_file_seed(input_filepath : str, output_filepath : str, seed_key : bytes)->bool:
    """
    Шифрует файл с использованием SEED в режиме CBC(Cipher Block Chaining) с паддингом ANSIX923
    Добавляет IV(Initialization Vector) в начало зашифрованного файла
    :param input_filepath: Путь к исходному файлу, который будет зашифрован
    :param output_filepath: Путь к выходному файлу, куда будут записаны зашифрованные данные
    :param seed_key: Симметричный ключ SEED, используемый для шифрования
    :return: Успешно ли прошло шифрование: да или нет
    """
    logger.debug("SEED file encryption started")

    start_time = perf_counter()

    try:
        settings, error = load_settings("settings.json")

        if error is not None or settings is None:
            raise ValueError("Invalid application settings")

        iv = os.urandom(int(settings["seed_block_size"]))

        cipher = Cipher(algorithms.SEED(seed_key), modes.CBC(iv))
        encryptor = cipher.encryptor()

        padder = padding.ANSIX923(algorithms.SEED.block_size).padder()

        encrypted_data = bytearray()
        input_size = 0

        with open(input_filepath, "rb") as infile:
            while True:
                chunk = infile.read(4096)

                if not chunk:
                    break

                input_size += len(chunk)

                padded_chunk = padder.update(chunk)
                encrypted_data.extend(encryptor.update(padded_chunk))

            final_padded_chunk = padder.finalize()

            encrypted_data.extend(
                encryptor.update(final_padded_chunk)
                + encryptor.finalize()
            )

        with open(output_filepath, "wb") as outfile:
            outfile.write(iv)
            outfile.write(encrypted_data)

        duration_ms = (perf_counter() - start_time) * 1000

        logger.info(
            "SEED file encrypted: input_bytes=%d duration_ms=%.2f",
            input_size,
            duration_ms,
        )

        return True

    except FileNotFoundError:
        logger.error(
            "SEED file encryption failed: file or directory not found"
        )
        return False

    except Exception as error:
        logger.error(
            "SEED file encryption failed: error_type=%s",
            type(error).__name__,
        )
        return False


def decrypt_file_seed(input_filepath : str, output_filepath : str, seed_key : bytes)->bool:
    """
    Расшифровывает файл, зашифрованный SEED в режиме CBC(Cipher Block Chaining) с паддингом ANSIX923
    :param input_filepath: Путь к зашифрованному файлу, который нужно расшифровать
    :param output_filepath: Путь к выходному файлу, куда будет записан расшифрованный текст
    :param seed_key: Симметричный ключ SEED, используемый для расшифрования
    :return: Успешно ли прошло расшифровывание: да или нет
    """
    logger.debug("SEED file decryption started")
    start_time = perf_counter()

    try:
        settings, error = load_settings("settings.json")

        if error is not None or settings is None:
            raise ValueError("Invalid application settings")

        block_size = int(settings["seed_block_size"])

        with open(input_filepath, "rb") as infile:
            iv = infile.read(block_size)

            if len(iv) != block_size:
                logger.error(
                    "SEED file decryption failed: "
                    "invalid initialization vector length"
                )
                return False

            cipher = Cipher(algorithms.SEED(seed_key), modes.CBC(iv))
            decryptor = cipher.decryptor()

            unpadder = padding.ANSIX923(algorithms.SEED.block_size).unpadder()

            ciphertext = b""

            while True:
                chunk = infile.read(4096)

                if not chunk:
                    break

                ciphertext += chunk

            decrypted_data = (
                    decryptor.update(ciphertext) + decryptor.finalize()
            )

            unpadded_data = (
                    unpadder.update(decrypted_data) + unpadder.finalize()
            )

        with open(output_filepath, "wb") as outfile:
            outfile.write(unpadded_data)

        duration_ms = (perf_counter() - start_time) * 1000

        logger.info(
            "SEED file decrypted: output_bytes=%d duration_ms=%.2f",
            len(unpadded_data),
            duration_ms,
        )

        return True

    except FileNotFoundError:
        logger.error(
            "SEED file decryption failed: file or directory not found"
        )
        return False

    except ValueError:
        logger.error(
            "SEED file decryption failed: "
            "invalid parameters or encrypted data"
        )
        return False

    except Exception as error:
        logger.error(
            "SEED file decryption failed: error_type=%s",
            type(error).__name__,
        )
        return False



def save_bytes_to_file(data : bytes, path : str)->bool:
    """
    Сохраняет зашифрованный ключ файл
    :param data: Зашифрованный ключ
    :param path: Путь к файлу сохранения
    :return: Успешно ли прошло сохранение: Да или Нет
    """
    logger.debug("Encrypted key saving started")
    try:
        read_and_write_in_file(path, 'wb', data)
        logger.info("Encrypted key saved successfully")
        return True
    except Exception as error:
        logger.error(
            "Encrypted key saving failed: error_type=%s",
            type(error).__name__,
        )
        return False


def load_bytes_from_file(path : str)-> bytes | None:
    """
    Загружает зашифрованный ключ из файла
    :param path: Путь к файлу
    :return: Зашифрованный ключ
    """
    logger.debug("Encrypted key loading started")
    try:
        data = read_and_write_in_file(path, 'rb')
        logger.debug("Encrypted key loaded successfully")
        return data
    except FileNotFoundError:
        logger.error("Encrypted key loading failed: file not found")
        return None
    except Exception as error:
        logger.error(
            "Encrypted key loading failed: error_type=%s",
            type(error).__name__,
        )
        return None
"""Модуль шифрования данных гибридной системой"""
import logging
from .utils import read_text_file, write_binary_file
from .asymmetric import decrypt_with_rsa
from .symmetric import encrypt_with_camellia

logger = logging.getLogger(__name__)


def run_encryption(input_file: str, private_key_path: str,
                   encrypted_symmetric_key_path: str, output_file: str,
                   crypto_config: dict) -> None:
    """Режим шифрования (п.2.1 - 2.2)"""
    logger.info("\n" + "=" * 60)
    logger.info("РЕЖИМ 2: ШИФРОВАНИЕ ДАННЫХ ГИБРИДНОЙ СИСТЕМОЙ")
    logger.info("=" * 60)
    
    logger.info("\n[2.1] Расшифровка симметричного ключа...")
    try:
        with open(encrypted_symmetric_key_path, 'rb') as f:
            encrypted_key = f.read()
        symmetric_key = decrypt_with_rsa(encrypted_key, private_key_path)
        logger.info(f"Симметричный ключ получен ({len(symmetric_key)} байт)")
    except FileNotFoundError:
        logger.error(f"Файл зашифрованного ключа не найден: {encrypted_symmetric_key_path}")
        raise
    except Exception as e:
        logger.error(f"Ошибка расшифровки симметричного ключа: {e}")
        raise
    
    logger.info(f"\n[2.2] Чтение исходного файла: {input_file}")
    plaintext = read_text_file(input_file)
    logger.info(f"Прочитано {len(plaintext)} байт")
    
    logger.info("[2.2] Шифрование данных Camellia (CBC)...")
    encrypted_data = encrypt_with_camellia(plaintext, symmetric_key, crypto_config)
    
    logger.info(f"[2.2] Сохранение зашифрованного файла: {output_file}")
    write_binary_file(output_file, encrypted_data)
    
    logger.info("\n" + "=" * 60)
    logger.info("[ГОТОВО] Шифрование завершено!")
    logger.info("=" * 60)
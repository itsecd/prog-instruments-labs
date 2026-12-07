"""Модуль дешифрования данных гибридной системой"""
import logging
from .utils import read_binary_file, write_text_file
from .asymmetric import decrypt_with_rsa
from .symmetric import decrypt_with_camellia

logger = logging.getLogger(__name__)


def run_decryption(encrypted_file: str, private_key_path: str,
                   encrypted_symmetric_key_path: str, output_file: str,
                   crypto_config: dict) -> None:
    """Режим дешифрования (п.3.1 - 3.2) с обработкой ошибок"""
    logger.info("\n" + "=" * 60)
    logger.info("РЕЖИМ 3: ДЕШИФРОВАНИЕ ДАННЫХ ГИБРИДНОЙ СИСТЕМОЙ")
    logger.info("=" * 60)
    
    logger.info("\n[3.1] Расшифровка симметричного ключа...")
    try:
        encrypted_key = read_binary_file(encrypted_symmetric_key_path)
        symmetric_key = decrypt_with_rsa(encrypted_key, private_key_path)
        logger.info(f"Симметричный ключ получен ({len(symmetric_key)} байт)")
    except ValueError as e:
        logger.error(f"Не удалось расшифровать симметричный ключ: {e}")
        logger.error("Возможные причины: неверный закрытый ключ или поврежден зашифрованный ключ.")
        return
    except Exception as e:
        logger.error(f"Непредвиденная ошибка при расшифровке ключа: {e}")
        return
    
    logger.info(f"\n[3.2] Чтение зашифрованного файла: {encrypted_file}")
    try:
        encrypted_data = read_binary_file(encrypted_file)
        logger.info(f"Прочитано {len(encrypted_data)} байт")
    except FileNotFoundError:
        logger.error(f"Файл не найден: {encrypted_file}")
        return
    except Exception as e:
        logger.error(f"Ошибка чтения файла: {e}")
        return
    
    logger.info("\n[3.3] Расшифровка данных Camellia (CBC)...")
    try:
        decrypted_data = decrypt_with_camellia(encrypted_data, symmetric_key, crypto_config)
        logger.info("Расшифровка выполнена успешно")
    except ValueError as e:
        logger.error(f"Ошибка при расшифровке: {e}")
        logger.error("Возможные причины:")
        logger.error("  - Зашифрованный файл поврежден (изменены байты)")
        logger.error("  - Неверный симметричный ключ")
        logger.error("  - Неправильный padding (данные были изменены)")
        return
    except Exception as e:
        logger.error(f"Непредвиденная ошибка при расшифровке: {e}")
        return
    
    logger.info(f"\n[3.4] Сохранение расшифрованного файла: {output_file}")
    try:
        write_text_file(output_file, decrypted_data)
        logger.info("Файл сохранен")
    except Exception as e:
        logger.error(f"Ошибка сохранения файла: {e}")
        return
    
    logger.info("\n" + "=" * 60)
    logger.info("[ГОТОВО] Дешифрование завершено успешно!")
    logger.info("=" * 60)
    
    try:
        preview = decrypted_data[:200].decode('utf-8')
        logger.info("\n[ПРЕВЬЮ РАСШИФРОВАННОГО ТЕКСТА]:")
        logger.info("-" * 50)
        logger.info(preview + ("..." if len(decrypted_data) > 200 else ""))
        logger.info("-" * 50)
    except UnicodeDecodeError:
        logger.error("\n[ПРЕДУПРЕЖДЕНИЕ] Расшифрованные данные не являются текстом UTF-8")
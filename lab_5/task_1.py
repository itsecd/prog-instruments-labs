"""Шифрование текста простой заменой символов (задание 1 лабораторной №1)."""

import logging
import random

from io_utils import get_data_dir, read_file, save_file, save_key, setup_logging

ALPHABET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ "

logger = logging.getLogger(__name__)


def generate_key():
    """Создаёт случайную перестановку букв алфавита."""
    shuffled = list(ALPHABET)
    random.shuffle(shuffled)
    logger.debug("Сгенерирована новая перестановка ключа")
    return dict(zip(ALPHABET, shuffled))


def process_text(text, key):
    """Шифрует текст, приводя символы к верхнему регистру."""
    return "".join(key.get(char.upper(), char) for char in text)


def print_mismatch(text, decrypted):
    """Печатает первое различие исходного и расшифрованного текста."""
    logger.error("Расшифровка не совпала с исходным текстом!")
    print("\nОшибка расшифровки!")
    print(f"   Длина исходного: {len(text)}")
    print(f"   Длина расшифрованного: {len(decrypted)}")
    for i in range(min(len(text), len(decrypted))):
        if text[i].upper() != decrypted[i].upper():
            print(f"   Первое различие на позиции {i}: '{text[i]}' vs '{decrypted[i]}'")
            logger.debug("Первое различие на позиции %d", i)
            break


def main():
    setup_logging()
    logger.info("Старт задания 1: шифрование текста")

    text = read_file("task1_source.txt")
    print(f"\nИсходный текст загружен из файла ({len(text)} симв.)")
    logger.debug("Загружено символов: %d", len(text))

    key = generate_key()
    logger.info("Ключ шифрования сгенерирован (%d замен)", len(key))

    encrypted = process_text(text, key)
    decrypted = process_text(encrypted, {v: k for k, v in key.items()})
    logger.info("Текст зашифрован и расшифрован обратно (%d симв.)", len(encrypted))

    save_file("task1_encrypted.txt", encrypted)
    save_key("task1_key.txt", key)
    save_file("task1_decrypted.txt", decrypted)
    logger.info("Результаты сохранены в: %s", get_data_dir())

    if text.strip().upper() == decrypted.strip().upper():
        print("\nТекст зашифрован и проверен")
        print(f"Файлы сохранены в: {get_data_dir()}")
    else:
        print_mismatch(text, decrypted)


if __name__ == "__main__":
    main()

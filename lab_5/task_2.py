"""Частотный анализ и дешифровка зашифрованного текста (задание 2 лабораторной №1)."""

import logging
import os
from collections import Counter

from io_utils import (
    display_char,
    get_data_dir,
    load_key,
    read_file,
    save_file,
    setup_logging,
)

logger = logging.getLogger(__name__)


def show_frequencies(freq, total):
    """Печатает таблицу частот символов в консоль."""
    print(f"\nВсего символов: {total}")
    print(f"Уникальных символов: {len(freq)}\n")
    print(f"{'№':<3} | {'Символ':<10} | {'Кол-во':<8} | {'%':<7}")
    print("-" * 50)
    for i, (char, count) in enumerate(freq):
        print(
            f"{i + 1:<3} | {display_char(char):<10} | {count:<8} | {count / total * 100:<7.1f}"
        )


def save_frequencies(freq, total):
    """Собирает частотную таблицу в текст и сохраняет её в файл."""
    logger.debug("Сохранение частотной таблицы: %d уникальных символов", len(freq))
    content = "ЧАСТОТНЫЙ АНАЛИЗ ЗАШИФРОВАННОГО ТЕКСТА\n" + "=" * 60 + "\n\n"
    content += f"Всего символов: {total}\nУникальных символов: {len(freq)}\n\n"
    content += f"{'Символ':<12} | {'Кол-во':<10} | {'Частота (%)':<12}\n"
    content += "-" * 60 + "\n"
    content += "".join(
        f"{display_char(char):<12} | {count:<10} | {count / total * 100:<12.2f}\n"
        for char, count in freq
    )
    save_file("task2_frequencies.txt", content)


def run_frequency_analysis(encrypted):
    """Считает частоты символов, выводит таблицу и сохраняет её в файл."""
    logger.info("Частотный анализ: %d символов в тексте", len(encrypted))
    counts = Counter(encrypted)
    total = sum(counts.values())
    freq = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    logger.debug("Три самых частых символа: %s", [char for char, _ in freq[:3]])

    show_frequencies(freq, total)
    save_frequencies(freq, total)
    print(f"\nЧастоты сохранены: {get_data_dir()}/task2_frequencies.txt")
    logger.info("Частотная таблица сохранена в task2_frequencies.txt")


def load_decryption_key(filename):
    """Читает ключ дешифровки. None — файла нет или замен в нём нет."""
    logger.info("Загрузка ключа дешифровки из файла: %s", filename)
    key = load_key(filename)
    if key is None:
        logger.error("Файл ключа '%s' не найден, дешифровка прервана", filename)
        print(f"\nОшибка: Файл '{filename}' не найден!")
        print(f"   Путь: {os.path.join(get_data_dir(), filename)}")
        print("\nСоздайте файл и заполните в формате:")
        print("   > -> [ПРОБЕЛ]")
        print("   2 -> О")
        print("   ...")
        return None
    if not key:
        logger.warning("Файл ключа '%s' пуст — замен в нём нет", filename)
        print(f"\nОшибка: Файл '{filename}' пуст — в нём нет замен!")
        return None
    logger.info("Ключ дешифровки готов: %d замен", len(key))
    return key


def print_key(key):
    """Печатает содержимое ключа дешифровки."""
    print(f"\nЗагружено замен: {len(key)}")
    print("\nКлюч дешифровки:")
    for char, letter in sorted(key.items()):
        print(f"  {display_char(char)} → {letter}")


def decrypt(text, key):
    """Расшифровывает текст с помощью ключа."""
    return "".join(key.get(char, char) for char in text)


def decrypt_and_save(encrypted, key):
    """Расшифровывает текст, сохраняет результат и печатает итог."""
    logger.info("Запуск дешифровки с ключом из %d замен", len(key))
    decrypted = decrypt(encrypted, key)
    save_file("task2_decrypted.txt", decrypted)
    logger.info("Дешифрованный текст сохранён: %d символов", len(decrypted))

    print("\nРезультат сохранен:")
    print(f"   - {get_data_dir()}/task2_decrypted.txt")
    print(f"   - {get_data_dir()}/task2_key_input.txt (ключ)")

    print(f"\nРАСШИФРОВАННЫЙ ТЕКСТ ({len(decrypted)} симв.):")
    print("-" * 70)
    print(decrypted)
    print("-" * 70)
    logger.info("Дешифровка завершена")
    print("\n=== ДЕШИФРОВКА ЗАВЕРШЕНА ===\n")


def main():
    setup_logging()
    logger.info("Старт задания 2: дешифровка (вариант 15)")

    print(f"\nРабочая папка: {get_data_dir()}")
    encrypted = read_file("task2_encrypted.txt")
    print(f"Зашифрованный текст загружен ({len(encrypted)} симв.)")

    run_frequency_analysis(encrypted)

    key = load_decryption_key("task2_key_input.txt")
    if key is None:
        logger.error("Дешифровка не выполнена: ключ не загружен")
        return

    print_key(key)
    decrypt_and_save(encrypted, key)


if __name__ == "__main__":
    main()

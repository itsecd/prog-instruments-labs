"""Шифрование текста простой заменой символов (задание 1 лабораторной №1)."""

import random

from io_utils import get_data_dir, read_file, save_file, save_key

ALPHABET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ "


def generate_key():
    """Создаёт случайную перестановку букв алфавита."""
    shuffled = list(ALPHABET)
    random.shuffle(shuffled)
    return dict(zip(ALPHABET, shuffled))


def process_text(text, key):
    """Шифрует текст, приводя символы к верхнему регистру."""
    return "".join(key.get(char.upper(), char) for char in text)


def print_mismatch(text, decrypted):
    """Печатает первое различие исходного и расшифрованного текста."""
    print("\nОшибка расшифровки!")
    print(f"   Длина исходного: {len(text)}")
    print(f"   Длина расшифрованного: {len(decrypted)}")
    for i in range(min(len(text), len(decrypted))):
        if text[i].upper() != decrypted[i].upper():
            print(f"   Первое различие на позиции {i}: '{text[i]}' vs '{decrypted[i]}'")
            break


def main():
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 1: ШИФРОВАНИЕ ТЕКСТА")
    print("=" * 60)

    text = read_file("task1_source.txt")
    print(f"\nИсходный текст загружен из файла ({len(text)} симв.)")

    key = generate_key()
    encrypted = process_text(text, key)
    decrypted = process_text(encrypted, {v: k for k, v in key.items()})

    save_file("task1_encrypted.txt", encrypted)
    save_key("task1_key.txt", key)
    save_file("task1_decrypted.txt", decrypted)

    if text.strip().upper() == decrypted.strip().upper():
        print("\nТекст зашифрован и проверен")
        print(f"Файлы сохранены в: {get_data_dir()}")
    else:
        print_mismatch(text, decrypted)


if __name__ == "__main__":
    main()

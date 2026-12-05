"""Модуль шифрования методом блочной двойной перестановки.

Содержит функции для загрузки/сохранения текста, предобработки,
генерации ключей и выполнения перестановок по строкам и столбцам.
"""

import random
from typing import Literal

from constants import RUS_ALPHABET

Matrix = list[list[str]]

DEFAULT_KEY_COLS = "столбец"
DEFAULT_KEY_ROWS = "строка"


def load_text(filename: str) -> str:
    """Загружает текст из файла в кодировке UTF-8.

    Args:
        filename: Имя файла для чтения.

    Returns:
        Содержимое файла.

    Raises:
        FileNotFoundError: Если файл не существует.
        OSError: При других ошибках ввода-вывода.
    """
    try:
        with open(filename, encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Файл {filename} не найден.") from exc
    except OSError as exc:
        raise OSError(f"Ошибка при чтении файла {filename}: {exc}") from exc


def save_text(filename: str, text: str) -> None:
    """Сохраняет текст в файл в кодировке UTF-8.

    Args:
        filename: Имя файла для записи.
        text: Текст для сохранения.

    Raises:
        OSError: При ошибках ввода-вывода.
    """
    try:
        with open(filename, "w", encoding="utf-8") as file:
            file.write(text)
        print(f"[OK] {filename}")
    except OSError as exc:
        raise OSError(f"Ошибка при записи файла {filename}: {exc}") from exc


def preprocess(text: str) -> str:
    """Приводит текст к нижнему регистру и оставляет только буквы русского алфавита и пробел.

    Args:
        text: Исходный текст.

    Returns:
        Очищенный текст.
    """
    allowed = set(RUS_ALPHABET + " ")
    return "".join(ch for ch in text.lower() if ch in allowed)


def repeat_key(key: str, length: int) -> str:
    """Повторяет ключ до заданной длины.

    Args:
        key: Исходный ключ.
        length: Необходимая длина.

    Returns:
        Ключ, повторённый или обрезанный до длины `length`.
    """
    key = key.lower() or "а"
    return (key * (length // len(key) + 1))[:length]


def get_permutation_order(key: str) -> list[int]:
    """Определяет порядок перестановки столбцов/строк на основе ключа.

    Индексы сортируются по лексикографическому порядку символов ключа.

    Args:
        key: Ключ для определения перестановки.

    Returns:
        Список индексов в порядке, соответствующем сортировке ключа.
    """
    return sorted(range(len(key)), key=lambda index: key[index])


def apply_permutation(
    matrix: Matrix,
    order: list[int],
    axis: Literal["cols", "rows"] = "cols",
) -> Matrix:
    """Применяет перестановку к матрице по строкам или столбцам.

    Args:
        matrix: Двумерный список символов.
        order: Новый порядок индексов.
        axis: Ось перестановки: "cols" (столбцы) или "rows" (строки).

    Returns:
        Матрица после перестановки.
    """
    row_count = len(matrix)
    col_count = len(matrix[0]) if row_count > 0 else 0
    if axis == "cols":
        return [[matrix[r][order[c]] for c in range(col_count)] for r in range(row_count)]
    return [matrix[order[r]] for r in range(row_count)]


def encrypt_block(block: str, rows: int, cols: int, key_cols: str, key_rows: str) -> str:
    """Шифрует один блок текста двойной перестановкой.

    Сначала переставляются столбцы, затем строки.

    Args:
        block: Исходный блок длиной rows * cols.
        rows: Количество строк в матрице.
        cols: Количество столбцов в матрице.
        key_cols: Ключ для перестановки столбцов.
        key_rows: Ключ для перестановки строк.

    Returns:
        Зашифрованный блок той же длины.
    """
    matrix = [list(block[i * cols : (i + 1) * cols]) for i in range(rows)]

    col_order = get_permutation_order(repeat_key(key_cols, cols))
    matrix = apply_permutation(matrix, col_order, "cols")

    row_order = get_permutation_order(repeat_key(key_rows, rows))
    matrix = apply_permutation(matrix, row_order, "rows")

    return "".join("".join(row) for row in matrix)


def encrypt_text(plaintext: str, rows: int, cols: int, key_cols: str, key_rows: str) -> str:
    """Разбивает текст на блоки размера rows * cols и шифрует каждый блок.

    Последний блок при необходимости дополняется случайными буквами из алфавита.

    Args:
        plaintext: Исходный открытый текст.
        rows: Количество строк в матрице.
        cols: Количество столбцов в матрице.
        key_cols: Ключ для перестановки столбцов.
        key_rows: Ключ для перестановки строк.

    Returns:
        Полный зашифрованный текст.

    Raises:
        ValueError: Если rows * cols == 0.
    """
    block_size = rows * cols
    if block_size == 0:
        raise ValueError("Размер блока (rows * cols) не может быть нулевым.")

    encrypted_blocks: list[str] = []
    for start in range(0, len(plaintext), block_size):
        block = plaintext[start : start + block_size]
        if len(block) < block_size:
            block += "".join(random.choice(RUS_ALPHABET) for _ in range(block_size - len(block)))
        encrypted_blocks.append(encrypt_block(block, rows, cols, key_cols, key_rows))
    return "".join(encrypted_blocks)


def save_key(filename: str, rows: int, cols: int, key_cols: str, key_rows: str) -> None:
    """Сохраняет параметры шифрования в текстовый файл.

    Args:
        filename: Имя файла для записи.
        rows: Количество строк в матрице.
        cols: Количество столбцов в матрице.
        key_cols: Ключ для перестановки столбцов.
        key_rows: Ключ для перестановки строк.

    Raises:
        OSError: При ошибках ввода-вывода.
    """
    content = f"ROWS={rows}\nCOLS={cols}\nKEY_COLS={key_cols}\nKEY_ROWS={key_rows}\n"
    with open(filename, "w", encoding="utf-8") as file:
        file.write(content)
    print(f"[OK] {filename}")


def main() -> None:
    """Загружает task1_original.txt, шифрует его и сохраняет результат и ключи.

    Очищает текст, запрашивает параметры шифрования у пользователя,
    выполняет шифрование и сохраняет результат в task1_encrypted.txt,
    а параметры ключей — в task1_key.txt.
    """
    print("=== Задание 1: блочная двойная перестановка ===")
    try:
        original = load_text("task1_original.txt")
    except OSError as exc:
        print(f"Ошибка: {exc}")
        return

    processed = preprocess(original)
    print(f"Длина текста после очистки: {len(processed)}")

    try:
        rows = int(input("Введите количество строк R: "))
        cols = int(input("Введите количество столбцов C: "))
    except ValueError:
        print("Ошибка: необходимо ввести целое число.")
        return

    key_cols = input("Ключ для столбцов: ").strip() or DEFAULT_KEY_COLS
    key_rows = input("Ключ для строк: ").strip() or DEFAULT_KEY_ROWS

    try:
        ciphertext = encrypt_text(processed, rows, cols, key_cols, key_rows)
    except ValueError as exc:
        print(f"Ошибка: {exc}")
        return

    try:
        save_text("task1_encrypted.txt", ciphertext)
        save_key("task1_key.txt", rows, cols, key_cols, key_rows)
        print("Готово.")
    except OSError as exc:
        print(f"Ошибка при сохранении результатов: {exc}")


if __name__ == "__main__":
    random.seed()
    main()

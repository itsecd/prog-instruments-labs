"""Интерактивное расшифрование методом частотного анализа."""

import json
from collections import Counter
from typing import Any

from constants import RUS_FREQ, RUS_LETTERS_LOWER

SubstMap = dict[str, str | None]

TOP_N = 30
LINE_WIDTH = 110
COL1_WIDTH = 38
COL2_WIDTH = 35
COL3_WIDTH = 30
RUS_LETTERS_WITH_SPACE = "абвгдежзийклмнопрстуфхцчшщъыьэюя "


def load_text(filename: str) -> str:
    """Загружает текст из файла в кодировке UTF-8.

    Args:
        filename: Имя файла для чтения.

    Returns:
        Содержимое файла.

    Raises:
        FileNotFoundError: Если файл не найден.
        OSError: При ошибке ввода-вывода.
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
        OSError: При ошибке ввода-вывода.
    """
    try:
        with open(filename, "w", encoding="utf-8") as file:
            file.write(text)
        print(f"[OK] {filename}")
    except OSError as exc:
        raise OSError(f"Ошибка при записи файла {filename}: {exc}") from exc


def save_json(filename: str, data: dict[str, Any]) -> None:
    """Сохраняет данные в JSON-файл с отступами и поддержкой кириллицы.

    Args:
        filename: Имя файла для записи.
        data: Сериализуемый словарь.

    Raises:
        OSError: При ошибке ввода-вывода.
        TypeError: Если данные не сериализуемы в JSON.
    """
    try:
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
        print(f"[OK] {filename}")
    except OSError as exc:
        raise OSError(f"Ошибка при записи JSON-файла {filename}: {exc}") from exc
    except TypeError as exc:
        raise TypeError(f"Ошибка сериализации данных в JSON: {exc}") from exc


def frequency_analysis_all(text: str) -> dict[str, float]:
    """Выполняет частотный анализ текста.

    Args:
        text: Анализируемый текст.

    Returns:
        Словарь «символ -> относительная частота».
    """
    total = len(text)
    if total == 0:
        return {}
    return {ch: count / total for ch, count in Counter(text).items()}


def display_char(ch: str) -> str:
    """Возвращает "_" для пробела, иначе сам символ.

    Args:
        ch: Символ.

    Returns:
        Символ, пригодный для вывода в таблице.
    """
    return "_" if ch == " " else ch


def format_freq_lines(freq: dict[str, float], top_n: int = TOP_N) -> list[str]:
    """Формирует строки «символ : частота» по убыванию частоты.

    Args:
        freq: Частоты символов.
        top_n: Сколько самых частых символов выводить.

    Returns:
        Список строк для таблицы.
    """
    sorted_freq = sorted(freq.items(), key=lambda item: item[1], reverse=True)[:top_n]
    return [f"{display_char(ch)} : {value:.6f}" for ch, value in sorted_freq]


def get_freq_lines(ciphertext: str, top_n: int = TOP_N) -> list[str]:
    """Возвращает строки с частотами символов шифротекста.

    Args:
        ciphertext: Шифротекст.
        top_n: Сколько самых частых символов выводить.

    Returns:
        Список строк для таблицы.
    """
    return format_freq_lines(frequency_analysis_all(ciphertext), top_n)


def get_rus_freq_lines(top_n: int = TOP_N) -> list[str]:
    """Возвращает строки с эталонными частотами русского языка.

    Args:
        top_n: Сколько самых частых символов выводить.

    Returns:
        Список строк для таблицы.
    """
    return format_freq_lines(RUS_FREQ, top_n)


def get_mapping_lines(subst_map: SubstMap) -> list[str]:
    """Формирует строки для таблицы замен.

    Args:
        subst_map: Текущая таблица замен.

    Returns:
        Список строк для таблицы.
    """
    items: list[str] = []
    for sym in sorted(subst_map):
        mapped = subst_map[sym]
        if mapped is None:
            items.append(f"{display_char(sym)} : ")
        else:
            items.append(f"{display_char(sym)} -> {mapped}")
    return items


def apply_substitutions(text: str, subst_map: SubstMap) -> str:
    """Применяет подстановки к тексту.

    Args:
        text: Исходный шифротекст.
        subst_map: Таблица замен.

    Returns:
        Текст с применёнными заменами; символы без замены остаются как есть.
    """
    result: list[str] = []
    for ch in text:
        mapped = subst_map.get(ch)
        result.append(ch if mapped is None else mapped)
    return "".join(result)


def print_three_columns(
    col1: list[str],
    col2: list[str],
    col3: list[str],
    width1: int = COL1_WIDTH,
    width2: int = COL2_WIDTH,
) -> None:
    """Выводит три колонки текста.

    Args:
        col1: Строки первой колонки.
        col2: Строки второй колонки.
        col3: Строки третьей колонки.
        width1: Ширина первой колонки.
        width2: Ширина второй колонки.
    """
    max_len = max(len(col1), len(col2), len(col3))
    padded = [col + [""] * (max_len - len(col)) for col in (col1, col2, col3)]
    for line1, line2, line3 in zip(*padded, strict=True):
        print(f"{line1:<{width1}} | {line2:<{width2}} | {line3}")


def build_reverse_key(subst_map: SubstMap) -> dict[str, str]:
    """Строит обратный ключ «открытая буква -> символ шифротекста».

    Буквы, для которых замена не задана, отображаются сами в себя.

    Args:
        subst_map: Таблица замен.

    Returns:
        Словарь для сохранения в task2_key.json.
    """
    reverse_key = {plain: sym for sym, plain in subst_map.items() if plain is not None}
    for ch in RUS_LETTERS_WITH_SPACE:
        reverse_key.setdefault(ch, ch)
    return reverse_key


def save_results(decrypted: str, subst_map: SubstMap, freq_all: dict[str, float]) -> None:
    """Сохраняет расшифрованный текст, ключ и частотный анализ.

    Args:
        decrypted: Расшифрованный текст.
        subst_map: Таблица замен.
        freq_all: Частоты символов шифротекста.

    Raises:
        OSError: При ошибке ввода-вывода.
        TypeError: Если данные не сериализуемы в JSON.
    """
    save_text("task2_decrypted.txt", decrypted)
    save_json("task2_key.json", dict(build_reverse_key(subst_map)))
    save_json("freq_analysis.json", dict(freq_all))


def parse_assignment(cmd: str) -> tuple[str, str] | str:
    """Разбирает команду вида «символ=буква».

    Args:
        cmd: Введённая пользователем команда.

    Returns:
        Пара (символ шифротекста, буква или пустая строка) либо текст ошибки.
    """
    if "=" not in cmd:
        return "Неверный формат. Используйте: символ=буква (например, Х=о или _= )"

    sym, rus = (part.strip() for part in cmd.split("=", 1))
    sym = " " if sym == "_" else sym
    rus = " " if rus == "_" else rus

    if len(sym) != 1:
        return "Слева должен быть ровно один символ"
    if rus and len(rus) != 1:
        return "Справа должна быть одна русская буква или пробел"
    if rus and rus.lower() not in RUS_LETTERS_LOWER:
        return "Недопустимая русская буква. Используйте буквы от а до я или _ для пробела."
    return sym, rus.lower()


def apply_assignment(subst_map: SubstMap, sym: str, rus: str) -> None:
    """Записывает замену в таблицу (пустая строка сбрасывает замену).

    Args:
        subst_map: Таблица замен (изменяется на месте).
        sym: Символ шифротекста.
        rus: Буква открытого текста или пустая строка.
    """
    if rus == "":
        subst_map[sym] = None
        print(f"[OK] Символ '{display_char(sym)}' больше не заменяется")
    else:
        subst_map[sym] = rus
        print(f"[OK] {display_char(sym)} -> {rus}")


def print_state(ciphertext: str, subst_map: SubstMap) -> str:
    """Выводит таблицы частот, замен и текущий расшифрованный текст.

    Args:
        ciphertext: Шифротекст.
        subst_map: Таблица замен.

    Returns:
        Текущий расшифрованный текст.
    """
    decrypted = apply_substitutions(ciphertext, subst_map)
    col1 = ["ЧАСТОТЫ ШИФРОТЕКСТА (все символы)", *get_freq_lines(ciphertext)]
    col2 = ["ЭТАЛОННЫЕ ЧАСТОТЫ", *get_rus_freq_lines()]
    col3 = ["ТАБЛИЦА ЗАМЕН", *get_mapping_lines(subst_map)]

    print("\n" + "=" * LINE_WIDTH)
    print_three_columns(col1, col2, col3)
    print("=" * LINE_WIDTH)
    print("\n=== РАСШИФРОВАННЫЙ ТЕКСТ (весь) ===")
    print(decrypted)
    print("=" * LINE_WIDTH)
    return decrypted


def try_save(decrypted: str, subst_map: SubstMap, freq_all: dict[str, float]) -> bool:
    """Сохраняет результаты и сообщает об ошибке, если она возникла.

    Args:
        decrypted: Расшифрованный текст.
        subst_map: Таблица замен.
        freq_all: Частоты символов шифротекста.

    Returns:
        True, если сохранение прошло успешно.
    """
    try:
        save_results(decrypted, subst_map, freq_all)
    except (OSError, TypeError) as exc:
        print(f"Ошибка при сохранении: {exc}")
        return False
    return True


def run_interactive(ciphertext: str, freq_all: dict[str, float]) -> SubstMap:
    """Запускает интерактивный цикл ручной подстановки.

    Args:
        ciphertext: Шифротекст.
        freq_all: Частоты символов шифротекста.

    Returns:
        Итоговая таблица замен.
    """
    subst_map: SubstMap = dict.fromkeys(sorted(set(ciphertext)))

    while True:
        decrypted = print_state(ciphertext, subst_map)
        cmd = input("\n> Введите команду (символ=буква / show / save / exit): ").strip()
        command = cmd.lower()

        if command == "exit":
            return subst_map
        if command == "save":
            try_save(decrypted, subst_map, freq_all)
            continue
        if command == "show":
            continue

        parsed = parse_assignment(cmd)
        if isinstance(parsed, str):
            print(parsed)
            continue
        apply_assignment(subst_map, *parsed)


def main() -> None:
    """Загружает шифротекст и запускает интерактивное расшифрование."""
    print("=== ИНТЕРАКТИВНОЕ РАСШИФРОВАНИЕ (ручная подстановка, строчные буквы) ===")
    try:
        ciphertext = load_text("task2_encrypted.txt")
    except OSError as exc:
        print(f"Критическая ошибка: {exc}")
        return

    freq_all = frequency_analysis_all(ciphertext)
    try:
        save_json("freq_analysis.json", dict(freq_all))
    except (OSError, TypeError) as exc:
        print(f"Ошибка при сохранении частотного анализа: {exc}")
        return

    subst_map = run_interactive(ciphertext, freq_all)

    answer = input("\nСохранить результаты перед выходом? (y/n): ").strip().lower()
    if answer == "y":
        final_decrypted = apply_substitutions(ciphertext, subst_map)
        if try_save(final_decrypted, subst_map, freq_all):
            print("Сохранено.")
    print("До свидания!")


if __name__ == "__main__":
    main()

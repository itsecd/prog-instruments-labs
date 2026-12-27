"""Общие функции чтения и записи файлов для обеих задач лабораторной №1."""

import os

SPACE_LABEL = "[ПРОБЕЛ]"


def get_data_dir():
    """Возвращает путь к папке с файлами данных."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, "data")


def read_file(filename):
    """Читает содержимое файла из папки данных."""
    path = os.path.join(get_data_dir(), filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def save_file(filename, content):
    """Записывает текст в файл в папке данных."""
    path = os.path.join(get_data_dir(), filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def display_char(char):
    """Показывает пробел меткой, чтобы он был виден в файлах и в выводе."""
    return SPACE_LABEL if char == " " else char


def parse_char(text):
    """Возвращает символ по его записи из файла (метка обратно в пробел)."""
    return " " if text == SPACE_LABEL else text


def save_key(filename, key):
    """Записывает словарь замен в файл в формате: <символ> -> <буква>."""
    lines = [
        f"{display_char(orig)} -> {display_char(sub)}\n" for orig, sub in key.items()
    ]
    save_file(filename, "".join(lines))


def load_key(filename):
    """Читает словарь замен из файла. None — файла нет, {} — замен в нём нет."""
    path = os.path.join(get_data_dir(), filename)
    if not os.path.exists(path):
        return None
    key = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "->" in line:
                parts = line.split("->")
                if len(parts) == 2:
                    key[parse_char(parts[0].strip())] = parse_char(parts[1].strip())
    return key

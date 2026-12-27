"""Тесты отрефакторенного кода лабораторной №1."""

import os

from io_utils import display_char, get_data_dir, load_key, parse_char, save_key
from task_1 import generate_key, process_text
from task_2 import decrypt


def test_display_char_shows_space_as_label():
    assert display_char(" ") == "[ПРОБЕЛ]"
    assert display_char("А") == "А"
    assert parse_char("[ПРОБЕЛ]") == " "
    assert parse_char("А") == "А"


def test_process_text_replaces_known_and_keeps_others():
    key = {"О": "1", "П": "Д"}
    assert process_text("привет, мир!", key) == "Дривет, мир!"


def test_process_text_roundtrip():
    key = generate_key()
    reverse = {v: k for k, v in key.items()}
    text = "Проверка шифрования, снова и снова!"
    encrypted = process_text(text, key)
    assert encrypted != text
    assert process_text(encrypted, reverse) == text.upper()


def test_save_and_load_key_roundtrip():
    key = generate_key()
    save_key("tmp_test_key.txt", key)
    loaded = load_key("tmp_test_key.txt")
    os.remove(os.path.join(get_data_dir(), "tmp_test_key.txt"))
    assert loaded == key


def test_load_key_missing_returns_none():
    assert load_key("no_such_key_file.txt") is None


def test_decrypt_replaces_only_known_chars():
    assert decrypt("AB12", {"A": "О"}) == "ОB12"
    assert decrypt("привет", {}) == "привет"

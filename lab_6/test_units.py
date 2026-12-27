"""Юнит-тесты для шифрования и дешифровки из лабораторной №1."""
import os
from unittest.mock import MagicMock, patch

import pytest

import task_1
import task_2


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Подменяет рабочую папку с данными на временную."""
    monkeypatch.setattr(task_1, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(task_2, "get_data_dir", lambda: str(tmp_path))
    return tmp_path


# --- Общие функции ввода-вывода ---

@pytest.mark.parametrize("module", [task_1, task_2], ids=["task_1", "task_2"])
def test_get_data_dir(module):
    """Папка data считается относительно папки модуля."""
    expected = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(module.__file__))), "data"
    )
    assert module.get_data_dir() == expected


@pytest.mark.parametrize("filename", ["missing.txt", "other_missing.txt"])
def test_read_file_missing(data_dir, filename):
    """Чтение отсутствующего файла вызывает FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        task_2.read_file(filename)


def test_read_write_roundtrip(data_dir):
    """save и read_file возвращают записанный текст без изменений."""
    task_1.save("note.txt", "тестовая строка\nвторая")
    assert task_1.read_file("note.txt") == "тестовая строка\nвторая"
    assert task_2.read_file("note.txt") == "тестовая строка\nвторая"


def test_save_key_format(data_dir):
    """save с ключом-словарём пишет пары, пробел помечается меткой."""
    task_1.save("key_out.txt", {" ": "Я", ">": " "})
    content = (data_dir / "key_out.txt").read_text(encoding="utf-8")
    assert content == "[ПРОБЕЛ] -> Я\n> -> [ПРОБЕЛ]\n"


@pytest.mark.parametrize(
    "lines, expected",
    [
        ("> -> [ПРОБЕЛ]\n", {">": " "}),
        ("[ПРОБЕЛ] -> Я\n", {" ": "Я"}),
        ("2 -> О\n", {"2": "О"}),
        ("[ПРОБЕЛ] -> [ПРОБЕЛ]\n", {" ": " "}),
        ("мусорная строка без стрелки\n", {}),
        ("1 -> 2 -> 3\n", {}),
    ],
)
def test_load_key_lines(data_dir, lines, expected):
    """load_key разбирает строки ключа, [ПРОБЕЛ] превращается в пробел."""
    (data_dir / "k.txt").write_text(lines, encoding="utf-8")
    assert task_2.load_key("k.txt") == expected


def test_load_key_missing_returns_none(data_dir):
    """Файла ключа нет — load_key возвращает None."""
    assert task_2.load_key("absent.txt") is None


def test_load_key_full_file(data_dir):
    """Ключ из файла с пробелом и обычными заменами разбирается целиком."""
    (data_dir / "k.txt").write_text("> -> [ПРОБЕЛ]\n2 -> О\n", encoding="utf-8")
    assert task_2.load_key("k.txt") == {">": " ", "2": "О"}


# --- Задание 1: ключ и шифрование ---

def test_generate_key_full_alphabet():
    """Ключ содержит все символы алфавита, значения не повторяются."""
    key = task_1.generate_key()
    assert set(key.keys()) == set(task_1.ALPHABET)
    assert len(set(key.values())) == len(task_1.ALPHABET)
    assert any(k != v for k, v in key.items())


def test_generate_key_deterministic():
    """С фиксированным random.seed ключ воспроизводится."""
    import random

    random.seed(1)
    first = task_1.generate_key()
    random.seed(1)
    second = task_1.generate_key()
    assert first == second


@pytest.mark.parametrize(
    "text, key, expected",
    [
        ("АБВ", {"А": "Я", "Б": "Ю"}, "ЯЮВ"),
        ("ПРИВЕТ", {"П": "X", "Р": "Y", "И": "Z"}, "XYZВЕТ"),
        ("abc", {"A": "1"}, "1bc"),
        ("привет, мир!", {"П": "А", "М": "Б", "И": "В", "Р": "Г", "Е": "Д", "Т": "Е"}, "АГВвДЕ, БВГ!"),
    ],
)
def test_process_text_parametrized(text, key, expected):
    """Шифрование приводит символы к верхнему регистру перед заменой."""
    assert task_1.process_text(text, key) == expected


@pytest.mark.parametrize("char", [",", ".", "\n", "!", "9", "-", "@"])
def test_process_text_keeps_unknown_chars(char):
    """Символы вне алфавита не изменяются."""
    assert task_1.process_text(char, {}) == char


def test_encrypt_decrypt_roundtrip():
    """Расшифровка обратным ключом возвращает исходный текст."""
    text = "Съешь этих мягких французских булок!"
    key = task_1.generate_key()
    inverse = {v: k for k, v in key.items()}
    assert task_1.process_text(task_1.process_text(text, key), inverse) == text.upper()


# --- Задание 1: main с моками ---

def test_task1_main_writes_files(data_dir, monkeypatch, capsys):
    """main шифрует, сохраняет файлы и печатает подтверждение."""
    monkeypatch.setattr(task_1, "read_file", lambda name: "Привет, Мир!")
    task_1.main()
    out = capsys.readouterr().out
    assert "Текст зашифрован и проверен" in out
    assert (data_dir / "task1_encrypted.txt").exists()
    assert (data_dir / "task1_key.txt").exists()
    decrypted = (data_dir / "task1_decrypted.txt").read_text(encoding="utf-8")
    assert decrypted == "ПРИВЕТ, МИР!"


def test_task1_main_saves_three_files(data_dir, monkeypatch):
    """Проверка вызовов записи через мок unittest.mock.patch."""
    monkeypatch.setattr(task_1, "read_file", lambda name: "АБВ")
    with patch("task_1.save", MagicMock()) as mock_save:
        task_1.main()
    names = [call.args[0] for call in mock_save.call_args_list]
    assert names == ["task1_encrypted.txt", "task1_key.txt", "task1_decrypted.txt"]
    assert mock_save.call_count == 3


def test_task1_main_reports_mismatch(data_dir, monkeypatch, capsys):
    """Если расшифровка не совпала, main печатает ошибку и первое различие."""
    monkeypatch.setattr(task_1, "read_file", lambda name: "АБВ")
    with patch("task_1.process_text", side_effect=["XYZ", "XYZ"]):
        task_1.main()
    out = capsys.readouterr().out
    assert "Ошибка расшифровки!" in out
    assert "Первое различие на позиции 0" in out


# --- Задание 2: дешифровка ---

@pytest.mark.parametrize(
    "text, key, expected",
    [
        ("ЯЮВ", {"Я": "А", "Ю": "Б", "В": "В"}, "АБВ"),
        ("абв", {"а": "Я", "б": "О", "в": "Л"}, "ЯОЛ"),
        ("ABC", {"A": "!"}, "!BC"),
    ],
)
def test_decrypt_parametrized(text, key, expected):
    """Расшифровка заменяет только известные символы."""
    assert task_2.decrypt(text, key) == expected


def test_decrypt_ignores_unknown_chars():
    """Символы вне ключа остаются без изменений."""
    assert task_2.decrypt("Привет!", {"П": "А"}) == "Аривет!"


def test_task2_main_end_to_end(data_dir, capsys):
    """main дешифрует текст из файла и сохраняет результат."""
    (data_dir / "task2_encrypted.txt").write_text("ЯЮВ", encoding="utf-8")
    (data_dir / "task2_key_input.txt").write_text(
        "> -> [ПРОБЕЛ]\nЯ -> А\nЮ -> Б\nВ -> В\n", encoding="utf-8"
    )
    task_2.main()
    out = capsys.readouterr().out
    assert "ДЕШИФРОВКА ЗАВЕРШЕНА" in out
    assert (data_dir / "task2_frequencies.txt").exists()
    assert (data_dir / "task2_decrypted.txt").read_text(encoding="utf-8") == "АБВ"


def test_task2_main_without_key(data_dir, capsys):
    """Без файла ключа main печатает подсказку и не создаёт результат."""
    (data_dir / "task2_encrypted.txt").write_text("ЯЮВ", encoding="utf-8")
    task_2.main()
    out = capsys.readouterr().out
    assert "не найден" in out
    assert not (data_dir / "task2_decrypted.txt").exists()

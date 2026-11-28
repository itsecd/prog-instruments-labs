import pytest
import json
from task_1.encrypt import encrypt_polybius, decrypt_polybius
from task_2.task2 import load_key


@pytest.mark.parametrize(
    "text, encrypt_map, expected",
    [
        ("A", {"A": "11"}, "11"),
        ("AB", {"A": "11", "B": "12"}, "11 12"),
        (" ", {" ": "13"}, "13"),
        ("", {"A": "11"}, ""),
    ],
)
def test_encrypt_polybius_parametrized(text, encrypt_map, expected):
    """Проверка шифрования различных входных данных (параметризованный тест)."""
    assert encrypt_polybius(text, encrypt_map) == expected


def test_load_key_success(tmp_path):
    """Проверка успешной загрузки ключа из временного файла (без мусора в системе)."""
    key_file = tmp_path / "test_key.json"
    key_file.write_text('{"A": "11", "B": "12"}', encoding="utf-8")

    result = load_key(str(key_file))
    assert result == {"A": "11", "B": "12"}


def test_load_key_file_not_found():
    """Проверяем, что функция теперь корректно выбрасывает ошибку, а не делает sys.exit."""
    with pytest.raises(FileNotFoundError, match="Ошибка: Файл .* не найден"):
        load_key("non_existent_file_12345.json")


def test_load_key_invalid_json(tmp_path):
    key_file = tmp_path / "bad_key.json"
    key_file.write_text('{"A": "11"', encoding="utf-8")

    with pytest.raises(ValueError, match="некорректный JSON"):
        load_key(str(key_file))


def test_encrypt_polybius_unknown_chars():
    """Проверка, что неизвестные символы заменяются на '??'."""
    encrypt_map = {"A": "11"}
    result = encrypt_polybius("ABC", encrypt_map)
    assert result == "11 ?? ??"


def test_decrypt_polybius_basic():
    encrypt_map = {"A": "11", "B": "12", " ": "13"}
    encrypted = "11 12 13 11"
    assert decrypt_polybius(encrypted, encrypt_map) == "AB A"


def test_decrypt_polybius_unknown_pairs():
    encrypt_map = {"A": "11"}
    encrypted = "11 99"
    assert decrypt_polybius(encrypted, encrypt_map) == "A?"

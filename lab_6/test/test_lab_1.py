from lab_1 import create_key, create_full_alphabet
import pytest

def test_create_key_lowercases():
    assert create_key("КЛЮЧ") == ["к", "л", "ю", "ч"]


def test_create_key_removes_duplicates_keeping_order():
    assert create_key("ааббвв") == ["а", "б", "в"]

def test_create_full_alphabet_basic():
    alphabet = "абвгд"
    key_chars = ["в", "б"]
    expected = ["в", "б", "а", "г", "д"]
    assert create_full_alphabet(alphabet, key_chars) == expected

@pytest.mark.parametrize(
    "alphabet, key, expected",
    [
        ("абвгде", "вг", ["в", "г", "а", "б", "д", "е"]),
        ("абв", "", ["а", "б", "в"]),
        ("абв", "я", ["я", "а", "б", "в"]),
        ("абв", "абв", ["а", "б", "в"]),
        ("ааббвв", "б", ["б", "а", "а", "в", "в"]),
    ]
)
def test_create_full_alphabet_parametrized(alphabet, key, expected):
    """
    Параметризованный тест для проверки различных вариаций ключа и алфавита.
    Считается нетривиальным тестом.
    """
    # Имитируем результат работы create_key
    key_chars = list(key.lower()) 
    assert create_full_alphabet(alphabet, key_chars) == expected
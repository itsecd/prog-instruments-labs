from lab_1 import (
    create_key, 
    create_full_alphabet, 
    create_polybius, 
    polybius_cipher,
    decryption
)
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
    key_chars = list(key.lower()) 
    assert create_full_alphabet(alphabet, key_chars) == expected

def test_create_polybius_structure():
    alphabet = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя. ,"
    full_alpha = create_full_alphabet(alphabet, [])
    codes = create_polybius(full_alpha) 
    assert len(codes) == 36
    assert codes["а"] == "11"
    assert codes["ё"] == "21"
    assert codes[" "] == "65" 
    assert codes[","] == "66"  


def test_polybius_cipher_basic():
    alphabet = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя. ,"
    full_alpha = create_full_alphabet(alphabet, [])
    codes = create_polybius(full_alpha)
    assert polybius_cipher("абв", codes) == "111213"

def test_polybius_cipher_ignores_unknown():
    alphabet = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя. ,"
    full_alpha = create_full_alphabet(alphabet, [])
    codes = create_polybius(full_alpha)
    assert polybius_cipher("аA1б", codes) == "1112"



@pytest.mark.parametrize(
    "original_text, key",
    [
        ("привет", "ключ"),
        ("шифр полибия", ""),
        ("а", "я"),
        ("тест, тест. тест", "программирование"),
    ]
)
def test_roundtrip_encryption_decryption(original_text, key):
    alphabet = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя. ,"
    key_chars = create_key(key)
    full_alpha = create_full_alphabet(alphabet, key_chars)
    codes = create_polybius(full_alpha)
    encrypted = polybius_cipher(original_text, codes)  
    decrypted = decryption(codes, encrypted)
    assert decrypted == original_text.lower()
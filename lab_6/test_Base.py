from Base_IB1 import atbash_cipher, load_key, load_text
import pytest


def test_atbash_cipher_basic():
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    assert atbash_cipher("hello", alphabet) == "fibby"


def test_atbash_cipher_empty_text():
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    assert atbash_cipher("", alphabet) == ""


def test_atbash_cipher_symmetric():
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    text = "hello world"
    encrypted = atbash_cipher(text, alphabet)
    decrypted = atbash_cipher(encrypted, alphabet)
    assert decrypted == text


def test_atbash_cipher_unknown_chars():
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    text = "Hello, World! 123"
    result = atbash_cipher(text, alphabet)
    assert result[0] == "H"
    assert result[5] == ","
    assert result[-3:] == "123"
    

def test_load_key_valid(tmp_path):
    key_file = tmp_path / "key.txt"
    key_file.write_text("abcdefghijklmnopqrstuvwxyz", encoding="utf-8")
    result = load_key(str(key_file))
    assert result == "abcdefghijklmnopqrstuvwxyz"


def test_load_key_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_key(str(tmp_path / "nonexistent.txt"))


def test_load_key_short(tmp_path):
    key_file = tmp_path / "key.txt"
    key_file.write_text("a", encoding="utf-8")
    with pytest.raises(ValueError):
        load_key(str(key_file))


def test_load_text_valid(tmp_path):
    text_file = tmp_path / "input.txt"
    original = "Hello, World! Тест на русском."
    text_file.write_text(original, encoding="utf-8")
    result = load_text(str(text_file))
    assert result == original


def test_load_text_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_text(str(tmp_path / "nonexistent.txt"))
from Base_IB1 import atbash_cipher, load_key, load_text, save_text
import pytest
from unittest.mock import patch, mock_open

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


def test_save_text(tmp_path):
    output_file = tmp_path / "output.txt"
    text_to_save = "Тестовый текст для сохранения."
    save_text(text_to_save, str(output_file))
    assert output_file.read_text(encoding="utf-8") == text_to_save


@patch("Base_IB1.os.path.exists")
def test_load_key_mock_os_path(mock_exists):
    mock_exists.return_value = False
    with pytest.raises(FileNotFoundError):
        load_key("/fake/path/key.txt")
    mock_exists.assert_called_once_with("/fake/path/key.txt")


@patch("Base_IB1.os.path.exists", return_value=True)
@patch("builtins.open", new_callable=mock_open, read_data="test content")
def test_load_text_mock_open(mock_file, mock_exists):
    result = load_text("/fake/path/input.txt")
    assert result == "test content"
    mock_file.assert_called_once_with("/fake/path/input.txt", "r", encoding="utf-8")
    mock_exists.assert_called_once_with("/fake/path/input.txt")


@patch("Base_IB1.os.path.exists")
def test_load_key_mock_file_not_exists(mock_exists):
    mock_exists.return_value = False
    with pytest.raises(FileNotFoundError) as exc_info:
        load_key("/nonexistent/key.txt")
    assert "Файл ключа не найден" in str(exc_info.value)
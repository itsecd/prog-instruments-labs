from Base_IB1 import atbash_cipher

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
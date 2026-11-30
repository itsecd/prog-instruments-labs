from lab_1 import create_key


def test_create_key_lowercases():
    assert create_key("КЛЮЧ") == ["к", "л", "ю", "ч"]


def test_create_key_removes_duplicates_keeping_order():
    assert create_key("ааббвв") == ["а", "б", "в"]
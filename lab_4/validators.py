"""Проверка значений контактного поля: телефон или email."""

import re

PHONE_PATTERN = re.compile(
    r"(?:8|\+7)\s?"
    r"(?:\(\d{3}\)\s?|\d{3}[\s\-]?)"
    r"\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"
)
LATIN_LETTER_PATTERN = re.compile(r"[a-zA-Z]")


def is_likely_email(value: str) -> bool:
    """Определяет, похоже ли значение на email.

    Args:
        value: Значение для проверки

    Returns:
        True если значение похоже на email, иначе False
    """
    return LATIN_LETTER_PATTERN.search(value) is not None


def is_valid_phone(phone: str) -> bool:
    """Проверка валидности номера телефона.

    Допустимы номера, начинающиеся с 8 или +7, с десятью цифрами после
    префикса, необязательными скобками вокруг кода, пробелами и дефисами.

    Args:
        phone: Номер телефона для проверки

    Returns:
        True если номер телефона валиден, иначе False
    """
    return PHONE_PATTERN.fullmatch(phone.strip()) is not None

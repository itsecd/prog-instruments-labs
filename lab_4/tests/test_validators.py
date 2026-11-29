"""Тесты проверки телефонов и email."""

import unittest

from validators import is_likely_email, is_valid_phone


class IsValidPhoneTest(unittest.TestCase):
    def test_valid_formats(self) -> None:
        valid_phones = [
            "89991234567",
            "+79991234567",
            "8 (999) 123-45-67",
            "8(999)123-45-67",
            "8 999 123 45 67",
            "+7 (999) 123-45-67",
            "+7 999 123-45-67",
            "  +7 999 123 45 67  ",
        ]
        for phone in valid_phones:
            with self.subTest(phone=phone):
                self.assertTrue(is_valid_phone(phone))

    def test_invalid_formats(self) -> None:
        invalid_phones = [
            "",
            "12345",
            "8999123456",
            "899912345678",
            "+8 999 123 45 67",
            "7 999 123 45 67",
            "8 (999 123-45-67",
            "8 999.123.45.67",
            "8-999-123-45-67",
        ]
        for phone in invalid_phones:
            with self.subTest(phone=phone):
                self.assertFalse(is_valid_phone(phone))


class IsLikelyEmailTest(unittest.TestCase):
    def test_email_has_latin_letters(self) -> None:
        self.assertTrue(is_likely_email("user@mail.com"))

    def test_phone_has_no_latin_letters(self) -> None:
        self.assertFalse(is_likely_email("+7 999 123-45-67"))

    def test_cyrillic_letters_do_not_count(self) -> None:
        self.assertFalse(is_likely_email("почта"))


if __name__ == "__main__":
    unittest.main()

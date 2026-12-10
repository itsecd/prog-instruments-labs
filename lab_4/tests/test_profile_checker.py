"""Тесты поиска анкет с некорректными телефонами."""

import unittest

from profile_checker import get_contact, is_invalid_profile, split_profiles
from tests.helpers import make_profile


class GetContactTest(unittest.TestCase):
    def test_returns_value_without_prefix(self) -> None:
        profile = make_profile(1, " +7 999 123-45-67 ")
        self.assertEqual(get_contact(profile), "+7 999 123-45-67")

    def test_returns_none_without_contact_line(self) -> None:
        self.assertIsNone(get_contact(["1)", "ФИО: Иванов Иван"]))


class IsInvalidProfileTest(unittest.TestCase):
    def test_valid_phone(self) -> None:
        self.assertFalse(is_invalid_profile(make_profile(1, "89991234567")))

    def test_invalid_phone(self) -> None:
        self.assertTrue(is_invalid_profile(make_profile(1, "12345")))

    def test_email_is_not_checked_as_phone(self) -> None:
        self.assertFalse(is_invalid_profile(make_profile(1, "user@mail.com")))

    def test_profile_without_contact_is_valid(self) -> None:
        self.assertFalse(is_invalid_profile(["1)", "ФИО: Иванов Иван"]))


class SplitProfilesTest(unittest.TestCase):
    def test_splits_valid_and_invalid(self) -> None:
        good = make_profile(1, "89991234567")
        bad = make_profile(2, "12345")
        email = make_profile(3, "user@mail.com")
        valid, invalid = split_profiles([good, bad, email])
        self.assertEqual(valid, [good, email])
        self.assertEqual(invalid, [bad])


if __name__ == "__main__":
    unittest.main()

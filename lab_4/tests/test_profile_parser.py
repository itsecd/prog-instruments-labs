"""Тесты разбора анкет."""

import unittest

from profile_parser import format_profiles, parse_profiles, split_into_lines
from tests.helpers import join_profiles, make_profile


class SplitIntoLinesTest(unittest.TestCase):
    def test_removes_empty_lines_and_spaces(self) -> None:
        self.assertEqual(split_into_lines("  a \n\n b\r\n"), ["a", "b"])


class ParseProfilesTest(unittest.TestCase):
    def test_parses_several_profiles(self) -> None:
        profiles = [make_profile(1, "89991234567"), make_profile(2, "12345")]
        self.assertEqual(parse_profiles(join_profiles(profiles)), profiles)

    def test_skips_text_outside_profiles(self) -> None:
        profile = make_profile(1, "89991234567")
        content = "заголовок файла\n" + join_profiles([profile])
        self.assertEqual(parse_profiles(content), [profile])

    def test_ignores_incomplete_profile_at_end(self) -> None:
        content = join_profiles([make_profile(1, "89991234567")]) + "\n2)\nФИО: Пётр"
        self.assertEqual(len(parse_profiles(content)), 1)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_profiles(""), [])


class FormatProfilesTest(unittest.TestCase):
    def test_roundtrip(self) -> None:
        profiles = [make_profile(1, "89991234567"), make_profile(2, "12345")]
        self.assertEqual(parse_profiles(format_profiles(profiles)), profiles)


if __name__ == "__main__":
    unittest.main()

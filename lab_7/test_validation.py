"""Regression checks for the original variant 26 validation rules."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from checksum import calculate_checksum
from main import BASE_DIR, _is_valid_date, validate_csv
from patterns import PATTERNS

ROW = [
    "+7-(999)-123-45-67",
    "200 OK",
    "12345678901",
    "12-34/56",
    "192.168.1.1",
    "45.0",
    "A+",
    "1-23456-789-0",
    "en-us",
    "2024-02-29",
]


class ValidationTests(unittest.TestCase):
    """Cover both the full data set and exceptional inputs."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sample.csv"

    def write_csv(self, *rows: list[str]) -> None:
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, delimiter=";").writerows(rows)

    def test_variant_26(self) -> None:
        result = validate_csv(BASE_DIR / "26.csv")
        self.assertEqual(result.row_count, 10_000)
        self.assertEqual(result.errors_by_field, dict.fromkeys(PATTERNS, 100))
        self.assertEqual(len(result.invalid_rows), 1000)
        self.assertEqual(
            calculate_checksum(result.invalid_rows.copy()),
            "bd74879b1889a27178f3e49b3a52c4dc",
        )

    def test_calendar_and_strict_format(self) -> None:
        for value in ("2000-02-29", "0001-01-01", "9999-12-31", "２０２４-02-29"):
            with self.subTest(value=value):
                self.assertTrue(_is_valid_date(value))
        for value in (
            "",
            "0000-01-01",
            "1900-02-29",
            "2023-02-29",
            "2024-04-31",
            "2024-13-01",
            "2024-2-29",
            "20240229",
            "2024-W09-4",
            "2024-02-29 ",
        ):
            with self.subTest(value=value):
                self.assertFalse(_is_valid_date(value))

    def test_reordered_columns_blank_lines_and_multiple_errors(self) -> None:
        bad = ROW.copy()
        bad[0], bad[-1] = "bad;phone", "2023-02-29"
        self.write_csv(list(reversed(PATTERNS)), [], ROW[::-1], [], bad[::-1])
        result = validate_csv(self.path, "utf-8")
        self.assertEqual(result.row_count, 2)
        self.assertEqual(result.invalid_rows, [1])
        self.assertEqual(result.errors_by_field["telephone"], 1)
        self.assertEqual(result.errors_by_field["date"], 1)
        self.assertEqual(sum(result.errors_by_field.values()), 2)

    def test_empty_file_and_invalid_headers(self) -> None:
        headers = list(PATTERNS)
        for row in ([], headers[:-1], headers[:-1] + [headers[0]], headers + ["extra"]):
            with self.subTest(headers=row):
                self.write_csv(row)
                with self.assertRaisesRegex(ValueError, "CSV headers"):
                    validate_csv(self.path, "utf-8")
        self.write_csv()
        with self.assertRaisesRegex(ValueError, "CSV headers"):
            validate_csv(self.path, "utf-8")

    def test_header_only(self) -> None:
        self.write_csv(list(PATTERNS))
        result = validate_csv(self.path, "utf-8")
        self.assertEqual(result.row_count, 0)
        self.assertEqual(result.invalid_rows, [])

    def test_incorrect_row_width(self) -> None:
        for row in (ROW[:-1], [*ROW, "extra"]):
            with self.subTest(width=len(row)):
                self.write_csv(list(PATTERNS), ROW, [], row)
                with self.assertRaisesRegex(ValueError, "Data row 1 "):
                    validate_csv(self.path, "utf-8")


if __name__ == "__main__":
    unittest.main()

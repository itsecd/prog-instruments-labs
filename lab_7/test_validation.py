import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import original_rows
from validate import invalid_rows

ROW = {
    "telephone": "+7-(910)-590-72-99",
    "height": "1.79",
    "inn": "012345678901",
    "identifier": "20-24/48",
    "occupation": "Web-программист",
    "latitude": "-90.000",
    "blood_type": "AB−",
    "issn": "4922-6966",
    "uuid": "45456CCE-B440-4576-A4DA-B3F47530254B",
    "date": "2024-02-29",
}


class ValidationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample.csv"

    def test_validation(self):
        for fields in (list(ROW), list(reversed(ROW))):
            with self.subTest(fields=fields):
                with self.path.open("w", encoding="utf-16", newline="") as file:
                    writer = csv.writer(file, delimiter=";")
                    writer.writerow(fields)
                    for changes in (
                        {},
                        {"date": "2023-02-29"},
                        {"blood_type": "ab+"},
                        {"occupation": "Физик;Химик"},
                        {"height": "", "inn": "123"},
                        {"date": "2000-02-29", "latitude": "90"},
                    ):
                        record = ROW | changes
                        writer.writerow([record[name] for name in fields])
                    writer.writerow(["short"])
                    writer.writerow([*ROW.values(), "extra"])

                expected = [1, 2, 3, 4, 6, 7]
                self.assertEqual(original_rows(self.path), expected)
                self.assertEqual(invalid_rows(self.path), expected)

    def test_invalid_header(self):
        self.path.write_text("inn;date\n", encoding="utf-16")
        for check in (original_rows, invalid_rows):
            with self.assertRaises(ValueError):
                check(self.path)

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from validate import invalid_rows, is_valid

SAMPLE = {
    "telephone": "+7-(910)-590-72-99",
    "height": "1.79",
    "inn": "255521036637",
    "identifier": "20-24/48",
    "occupation": "Web-программист",
    "latitude": "-90.000",
    "blood_type": "AB−",
    "issn": "4922-6966",
    "uuid": "45456cce-b440-4576-a4da-b3f47530254b",
    "date": "2024-02-29",
}


class ValidationTests(unittest.TestCase):
    def test_valid_fields(self):
        for field, value in SAMPLE.items():
            with self.subTest(field=field):
                self.assertTrue(is_valid(field, value))
        self.assertTrue(is_valid("latitude", "90"))
        self.assertTrue(is_valid("occupation", "Слесарь по ремонту"))

    def test_invalid_fields(self):
        cases = {
            "telephone": ["+7-910-590-72-99", "8-(910)-590-72-99"],
            "height": ["1,79", "10.00", "1.790"],
            "inn": ["2555210366370", "25552103663A"],
            "identifier": ["20_24/48"],
            "occupation": ["Физик2", "-Физик"],
            "latitude": ["90.01", "-91", "58,691349"],
            "blood_type": ["O-", "XY+"],
            "issn": ["49226966"],
            "uuid": [SAMPLE["uuid"] + "a"],
            "date": ["2023-02-29", "2024-04-31", "2024/01/01"],
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    self.assertFalse(is_valid(field, value))

    def test_row_numbers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            with path.open("w", encoding="utf-16", newline="") as file:
                writer = csv.writer(file, delimiter=";")
                writer.writerow(SAMPLE)
                writer.writerow(dict(SAMPLE, height="1", inn="").values())
                writer.writerow(SAMPLE.values())
                writer.writerow(["короткая строка"])
                writer.writerow([*SAMPLE.values(), "лишнее поле"])
            self.assertEqual(invalid_rows(path), [0, 2, 3])

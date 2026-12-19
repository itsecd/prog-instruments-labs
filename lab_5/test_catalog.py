import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from catalog import ROOT, Mouse, export_catalog, parse_card


class CatalogTests(unittest.TestCase):
    def test_normalization(self) -> None:
        card = "Mini | 5 990,50 руб. | 52,5 г | 26 000 dpi | нет в наличии"
        expected = Mouse("MS-1000", "Mini", "5990.50", "52.5", 26000, 0)
        self.assertEqual(parse_card("MS-1000", card), expected)

    def test_invalid_fields(self) -> None:
        valid = ["Mini", "5990 ₽", "52 г", "26000 DPI", "7 шт."]
        for index, value in enumerate(["", "5 99 ₽", "-1 г", "26O00 DPI", "7 шт. x"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parts = valid.copy()
                parts[index] = value
                parse_card("MS-1000", " | ".join(parts))

    def test_invalid_sku(self) -> None:
        with self.assertRaisesRegex(ValueError, "артикул"):
            parse_card("MS1000", "Mini | 5990 ₽ | 52 г | 26000 DPI | 7 шт.")

    def test_export(self) -> None:
        with TemporaryDirectory() as folder:
            target = Path(folder) / "out.csv"
            self.assertEqual(export_catalog(ROOT / "catalog.html", target), (5, 3))
            with target.open(encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source, delimiter=";"))
            self.assertEqual(len(rows), 5)
            self.assertEqual(len({row["sku"] for row in rows}), 5)
            self.assertEqual(rows[0]["price_rub"], "5990.00")
            self.assertEqual(rows[2]["name"], "Click & Go")

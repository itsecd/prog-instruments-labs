import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from grades import CONFIG_DIR, load_config, summarize


class GradesTest(unittest.TestCase):
    def test_layers(self):
        dev = load_config("dev")
        prod = load_config("prod")
        self.assertEqual(dev["report"], {"precision": 2, "show_grades": True})
        self.assertEqual(prod["report"], {"precision": 1, "show_grades": False})
        self.assertEqual(dev["grades"], prod["grades"])

    def test_boundaries(self):
        result = summarize([0, 59, 60, 100], load_config("prod")["grades"])
        self.assertEqual(result, {"average": 54.75, "passed": 2, "failed": 2})

    def test_invalid_grades(self):
        scale = load_config("dev")["grades"]
        for grades in ([], [-1], [101], [True], [float("nan")]):
            with self.subTest(grades=grades), self.assertRaises(ValueError):
                summarize(grades, scale)

    def test_custom_passing_grade(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "base.yaml").write_bytes((CONFIG_DIR / "base.yaml").read_bytes())
            override = folder / "dev.yaml"
            override.write_text("grades: {passing: 75}", encoding="utf-8")
            scale = load_config("dev", folder)["grades"]
            self.assertEqual(summarize([60, 75], scale)["passed"], 1)
            override.write_text("grades: {passing: 101}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config("dev", folder)

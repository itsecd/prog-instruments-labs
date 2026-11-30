import contextlib
import io
import unittest

from grades import main, summarize


class GradeTests(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(summarize([50, 60, 70]),
                         {"average": 60, "passed": 2, "failed": 1})

    def test_boundary_values(self):
        self.assertEqual(summarize([0, 100])["passed"], 1)

    def test_empty(self):
        with self.assertRaises(ValueError):
            summarize([])

    def test_out_of_range(self):
        for value in (-1, 101):
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize([value])

    def test_non_numeric(self):
        for value in (True, "60"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize([value])

    def test_cli(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["50", "60", "70"]), 0)
        self.assertEqual(output.getvalue(),
                         "Average: 60.00\nPassed: 2\nFailed: 1\n")


if __name__ == "__main__":
    unittest.main()

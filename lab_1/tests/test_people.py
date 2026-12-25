import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import func

ROOT = Path(__file__).resolve().parents[1]


class PeopleTests(unittest.TestCase):
    def test_get_args(self) -> None:
        with patch.object(sys, "argv", ["main.py", "data.txt", "result.txt"]):
            self.assertEqual(func.get_args(), ("data.txt", "result.txt"))

    def test_correct_dates(self) -> None:
        for value in ("1.1.1900", "02.7.1958", "2-07-1958", "31/12/2025"):
            with self.subTest(value=value):
                self.assertTrue(func.is_correct_date(value))

    def test_incorrect_dates(self) -> None:
        for value in (
            "1.1.1899",
            "1.1.2026",
            "0.12.1990",
            "32.2.1980",
            "4.00.2001",
            "25.15.1995",
            "1/2-2000",
            "26 09 1984",
            "1.1.1990 г.",
            "",
        ):
            with self.subTest(value=value):
                self.assertFalse(func.is_correct_date(value))

    def test_parse_people(self) -> None:
        lines = [
            "1)\n",
            "Фамилия: Иванов\n",
            "Имя: Алексей\n",
            "Дата рождения: 15.03.1985\n",
            "\n",
            "2)\n",
            "Фамилия: Петрова\n",
            "Дата рождения: 22-07-1990\n",
        ]
        self.assertEqual(
            func.parse_people(lines),
            [("Иванов", (1985, 3, 15)), ("Петрова", (1990, 7, 22))],
        )

    def test_skip_incomplete_records(self) -> None:
        lines = [
            "Фамилия: Иванов\n\n",
            "Дата рождения: 5.3.1990\n\n",
            "Фамилия: \nИмя: Анна\nДата рождения: 5.3.1990\n\n",
            "Фамилия: Орлов\nДата рождения: 01-03/1990\n\n",
            "Фамилия: Сидоров\nДата рождения: 30/01/2001\n",
        ]
        self.assertEqual(func.parse_people(lines), [("Сидоров", (2001, 1, 30))])


class FileTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "входные данные.txt"
        self.output = Path(directory.name) / "результат.txt"

    def test_read_file(self) -> None:
        self.source.write_text("Иванов\nПетрова\n", encoding="utf-8")
        self.assertEqual(func.read_file(str(self.source)), ["Иванов\n", "Петрова\n"])

    def test_read_missing_file(self) -> None:
        self.assertIsNone(func.read_file(str(self.source)))

    def test_write_file(self) -> None:
        func.write_file([("Осипова", (1958, 7, 2))], str(self.output))
        self.assertEqual(self.output.read_text(encoding="utf-8"), "Осипова: 02.07.1958\n")

    def test_process_people_stable_sort(self) -> None:
        lines = [
            "Фамилия: Серов\nДата рождения: 1/2/2000\n\n",
            "Фамилия: Зотов\nДата рождения: 20-1-2000\n\n",
            "Фамилия: Астахов\nДата рождения: 20.01.2000\n",
        ]
        func.process_people(lines, str(self.output))
        self.assertEqual(
            self.output.read_text(encoding="utf-8"),
            "Зотов: 20.01.2000\nАстахов: 20.01.2000\nСеров: 01.02.2000\n",
        )

    def run_cli(self, *paths: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "main.py"), *paths],
            capture_output=True,
            encoding="utf-8",
            check=False,
        )

    def test_reference_output(self) -> None:
        result = self.run_cli(ROOT / "data.txt", self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = (ROOT / "tests" / "expected.txt").read_text(encoding="utf-8")
        self.assertEqual(self.output.read_text(encoding="utf-8"), expected)

    def test_missing_argument(self) -> None:
        self.assertEqual(self.run_cli(self.source).returncode, 2)

    def test_invalid_input_preserves_output(self) -> None:
        self.output.write_bytes(b"old")
        for content in (None, b"", b" \n", b"\xff\xfe"):
            with self.subTest(content=content):
                if content is not None:
                    self.source.write_bytes(content)
                result = self.run_cli(self.source, self.output)
                self.assertEqual(result.returncode, 1)
                self.assertTrue(result.stderr)
                self.assertEqual(self.output.read_bytes(), b"old")

    def test_cannot_overwrite_source(self) -> None:
        self.source.write_bytes(b"original")
        result = self.run_cli(self.source, self.source)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.source.read_bytes(), b"original")

    def test_write_failure(self) -> None:
        result = self.run_cli(ROOT / "data.txt", self.output.parent)
        self.assertEqual(result.returncode, 1)
        self.assertTrue(result.stderr)
        self.assertFalse(result.stdout)

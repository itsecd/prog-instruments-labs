"""Тесты обработки файла и точки входа."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from main import main
from models import ProcessingStats
from processor import process_profiles
from tests.helpers import join_profiles, make_profile


class ProcessProfilesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.input_file = Path(self._directory.name) / "input.txt"
        self.output_file = Path(self._directory.name) / "output.txt"

    def run_processing(self) -> tuple[ProcessingStats, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            stats = process_profiles(self.input_file, self.output_file)
        return stats, buffer.getvalue()

    def test_removes_invalid_profiles_from_output(self) -> None:
        good = make_profile(1, "89991234567")
        bad = make_profile(2, "12345")
        self.input_file.write_text(join_profiles([good, bad]), encoding="utf-8")

        stats, output = self.run_processing()

        self.assertEqual(stats, ProcessingStats(total=2, invalid=1, valid=1))
        self.assertEqual(
            self.output_file.read_text(encoding="utf-8"), join_profiles([good])
        )
        self.assertIn("Некорректный номер телефона: 12345", output)

    def test_copies_file_when_everything_is_valid(self) -> None:
        content = join_profiles([make_profile(1, "89991234567")])
        self.input_file.write_text(content, encoding="utf-8")

        stats, output = self.run_processing()

        self.assertEqual(stats, ProcessingStats(total=1, invalid=0, valid=1))
        self.assertEqual(self.output_file.read_text(encoding="utf-8"), content)
        self.assertIn("не найдено", output)

    def test_missing_input_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            process_profiles(self.input_file, self.output_file)


class MainTest(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.input_file = Path(self._directory.name) / "input.txt"
        self.output_file = Path(self._directory.name) / "output.txt"

    def run_main(self, *arguments: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(arguments))
        return code, out.getvalue(), err.getvalue()

    def test_success_returns_zero(self) -> None:
        self.input_file.write_text(
            join_profiles([make_profile(1, "89991234567")]), encoding="utf-8"
        )
        code, out, _ = self.run_main(str(self.input_file), str(self.output_file))
        self.assertEqual(code, 0)
        self.assertIn("Всего анкет: 1", out)

    def test_missing_file_returns_error_code(self) -> None:
        code, _, err = self.run_main(str(self.input_file), str(self.output_file))
        self.assertEqual(code, 1)
        self.assertIn("не найден", err)

    def test_same_input_and_output_is_rejected(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main([str(self.input_file), str(self.input_file)])


if __name__ == "__main__":
    unittest.main()

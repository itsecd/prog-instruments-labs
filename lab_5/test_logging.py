"""Integration tests for Expense Tracker logging."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SOURCE_DIR = Path(__file__).resolve().parent


class LoggingTests(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

        for name in ("expense_tracker.py", "logging_config.py"):
            shutil.copy2(SOURCE_DIR / name, self.work / name)

    def run_python(self, *args, level="DEBUG"):
        env = os.environ.copy()
        env["EXPENSE_TRACKER_LOG_LEVEL"] = level

        return subprocess.run(
            [sys.executable, *args],
            cwd=self.work,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def run_cli(self, *args, level="DEBUG"):
        return self.run_python(
            "expense_tracker.py", *args, level=level
        )

    def read_logs(self):
        path = self.work / "logs" / "expense_tracker.log"
        return path.read_text(encoding="utf-8")

    def test_expense_operations(self):
        result = self.run_cli(
            "add",
            "--amount", "12.5",
            "--category", "Food",
            "--date", "2025-10-01",
        )
        self.assertEqual(result.returncode, 0)

        result = self.run_cli("list")
        self.assertEqual(result.returncode, 0)
        self.assertIn("Food", result.stdout)

        for group in ("category", "month"):
            result = self.run_cli("summary", "--by", group)
            self.assertEqual(result.returncode, 0)
            self.assertIn("12.50", result.stdout)

        logs = self.read_logs()
        self.assertIn("Expense record saved", logs)
        self.assertIn("Generated summary by category", logs)
        self.assertIn("Generated summary by month", logs)

    def test_invalid_input(self):
        result = self.run_cli(
            "add", "--amount", "-5", "--category", "Food"
        )
        self.assertNotEqual(result.returncode, 0)

        result = self.run_cli(
            "add",
            "--amount", "10",
            "--category", "Food",
            "--date", "2025-99-99",
        )
        self.assertNotEqual(result.returncode, 0)

        logs = self.read_logs()
        self.assertIn("WARNING", logs)
        self.assertIn("Non-positive expense amount rejected", logs)
        self.assertIn("Invalid expense date rejected", logs)

    def test_invalid_csv(self):
        path = self.work / "expenses.csv"
        path.write_text(
            "date,amount,category,note\n"
            "2025-10-01,12.5,Food,Lunch\n"
            "2025-10-02,abc,Food,Invalid\n"
            ",10,Food,Missing date\n",
            encoding="utf-8",
        )

        result = self.run_cli("list")

        self.assertEqual(result.returncode, 0)
        self.assertIn("Lunch", result.stdout)
        self.assertNotIn("Invalid", result.stdout)
        self.assertNotIn("Missing date", result.stdout)

        logs = self.read_logs()
        self.assertIn("CSV row skipped: invalid amount", logs)
        self.assertIn("CSV row skipped: missing required fields", logs)

    def test_file_error(self):
        (self.work / "expenses.csv").mkdir()

        result = self.run_cli("list")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ERROR", self.read_logs())
        self.assertIn("File operation failed", self.read_logs())

    def test_console_filtering(self):
        result = self.run_cli("list", level="DEBUG")
        self.assertEqual(result.returncode, 0)
        self.assertIn("Starting CSV read", result.stderr)

        result = self.run_cli("list", level="WARNING")
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("Starting CSV read", result.stderr)

        self.assertIn("Starting CSV read", self.read_logs())

    def test_log_rotation(self):
        result = self.run_python(
            "-c",
            "from logging_config import setup_logging\n"
            "logger = setup_logging()\n"
            "for number in range(4500):\n"
            "    logger.debug('Rotation %d: %s', number, 'x' * 1200)",
            level="WARNING",
        )

        self.assertEqual(result.returncode, 0)

        files = {
            path.name
            for path in (self.work / "logs").glob(
                "expense_tracker.log*"
            )
        }

        self.assertEqual(
            files,
            {
                "expense_tracker.log",
                "expense_tracker.log.1",
                "expense_tracker.log.2",
                "expense_tracker.log.3",
            },
        )

        self.assertIn("Rotation 4499:", self.read_logs())


if __name__ == "__main__":
    unittest.main()

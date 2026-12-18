"""Verify YAML profiles through the Expense Tracker command line."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.project = self.directory / "project"
        self.project.mkdir()
        source = Path(__file__).resolve().parent
        for name in ("expense_tracker.py", "settings.py"):
            shutil.copyfile(source / name, self.project / name)
        shutil.copytree(source / "configs", self.project / "configs")

    def cli(self, *args):
        return subprocess.check_output(
            [sys.executable, str(self.project / "expense_tracker.py"), *args],
            cwd=self.directory,
            text=True,
        )

    def add_dev_expense(self):
        self.cli(
            "--profile", "dev", "add",
            "--amount", "12.5", "--category", "Food", "--date", "2026-01-15",
        )

    def test_prod_uses_base_grouping_and_default_profile(self):
        self.cli("add", "--amount", "7", "--category", "Books")
        self.assertIn("Summary by category", self.cli("summary"))
        self.assertIn("Books", self.cli("--profile", "prod", "list"))
        self.assertTrue((self.project / "expenses.csv").is_file())
        self.assertFalse((self.directory / "expenses.csv").exists())

    def test_dev_overrides_grouping_and_keeps_data_separate(self):
        self.add_dev_expense()
        self.assertIn("Summary by month", self.cli("--profile", "dev", "summary"))
        self.assertIn("2026-01", self.cli("--profile", "dev", "summary"))
        self.assertTrue((self.project / "expenses.dev.csv").is_file())
        self.assertIn("No expenses yet", self.cli("--profile", "prod", "list"))

    def test_by_flag_overrides_yaml_default(self):
        self.add_dev_expense()
        output = self.cli("--profile", "dev", "summary", "--by", "category")
        self.assertIn("Summary by category", output)
        self.assertIn("Food", output)


if __name__ == "__main__":
    unittest.main()

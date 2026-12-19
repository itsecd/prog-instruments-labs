import subprocess
import sys
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from catalog import ROOT, main


class LoggingTests(unittest.TestCase):
    def test_console_and_file(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("catalog.py", "catalog.html"):
                copyfile(ROOT / name, root / name)
            result = subprocess.run(
                [sys.executable, "-X", "utf8", str(root / "catalog.py")],
                capture_output=True,
                encoding="utf-8",
                check=True,
            )
            logs = (root / "catalog.log").read_text(encoding="utf-8")
            self.assertEqual(logs.count("| DEBUG |"), 5)
            self.assertNotIn("| DEBUG |", result.stderr)
            for output in (result.stderr, logs):
                self.assertEqual(output.count("| WARNING |"), 3)
                self.assertIn("неверная цена", output)
                self.assertIn("неверное разрешение", output)
                self.assertIn("повтор артикула", output)
                self.assertIn("Записано в mice.csv: 5. Пропущено: 3.", output)

    def test_missing_catalog(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "out.csv"
            with self.assertLogs("catalog", level="ERROR") as errors:
                self.assertEqual(main(root / "missing.html", target), 1)
            self.assertIn("FileNotFoundError", errors.output[0])
            self.assertFalse(target.exists())

    def test_invalid_encoding(self) -> None:
        with TemporaryDirectory() as folder:
            source = Path(folder) / "bad.html"
            source.write_bytes(bytes([255]))
            with self.assertLogs("catalog", level="ERROR") as errors:
                self.assertEqual(main(source, source.with_suffix(".csv")), 1)
            self.assertIn("UnicodeDecodeError", errors.output[0])

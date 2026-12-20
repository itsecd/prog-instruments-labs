"""Проверка запуска приложения и записей журнала."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).with_name("main.py")


class LoggingIntegrationTests(unittest.TestCase):
    def run_app(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ, MPLBACKEND="Agg")
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True, text=True, env=env, check=False,
        )

    def test_success_and_file_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, log = root / "input.png", root / "output.png", root / "app.log"
            Image.new("RGB", (5, 4), (32, 64, 128)).save(source)
            result = self.run_app(str(source), str(output), "--no-display", "--noise-level", "0",
                                  "--log-file", str(log), "--log-level", "DEBUG")
            self.assertEqual(result.returncode, 0, result.stderr)
            with Image.open(output) as actual, Image.open(source) as expected:
                self.assertEqual(list(actual.getdata()), list(expected.getdata()))
            contents = log.read_text(encoding="utf-8")
            for event in ("processing started", "Image loaded", "Adding white noise",
                          "Noise applied", "level is zero", "image saved", "processing completed"):
                self.assertIn(event, contents)

    def test_missing_input_logs_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.run_app(str(root / "missing.png"), str(root / "out.png"), "--no-display")
            self.assertEqual(result.returncode, 1)
            self.assertIn("ERROR", result.stderr)
            self.assertIn("Image processing failed", result.stderr)
            self.assertIn("Traceback", result.stderr)
            self.assertFalse((root / "out.png").exists())

    def test_invalid_noise_level(self) -> None:
        result = self.run_app("input.png", "output.png", "--noise-level", "-1", "--no-display")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid noise level", result.stderr)


if __name__ == "__main__":
    unittest.main()

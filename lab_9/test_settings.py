import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError, MissingMandatoryValue, ValidationError

from settings import CONFIG_DIR, load_settings


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        base = (CONFIG_DIR / "base.yaml").read_text(encoding="utf-8")
        (self.directory / "base.yaml").write_text(base, encoding="utf-8")

    def test_profiles(self):
        prod = load_settings()
        dev = load_settings("dev")
        self.assertEqual(prod, load_settings("prod"))
        self.assertEqual((prod.transfer.limit, prod.transfer.timeout), (20, 30))
        self.assertEqual((dev.transfer.limit, dev.transfer.timeout), (2, 5))
        self.assertEqual((prod.output, prod.log_level), ("images", "INFO"))
        self.assertEqual((dev.output, dev.log_level), ("images-dev", "DEBUG"))
        for config in (dev, prod):
            self.assertEqual(config.transfer.chunk_size, 65536)
            self.assertEqual(config.transfer.max_bytes, 20 * 1024 * 1024)

    def test_override_one_field(self):
        (self.directory / "prod.yaml").write_text("transfer:\n  limit: 7\n", encoding="utf-8")
        config = load_settings(directory=self.directory)
        self.assertEqual(config.transfer.limit, 7)
        self.assertEqual(config.transfer.timeout, 30)

    def test_cli_from_another_directory(self):
        script = Path(__file__).with_name("download.py").resolve()
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--env",
                "dev",
                "--limit",
                "3",
                "-o",
                "demo",
                "--show-config",
            ],
            cwd=self.directory,
            capture_output=True,
            text=True,
            check=True,
        )
        config = OmegaConf.create(result.stdout)
        self.assertEqual(config.transfer.limit, 3)
        self.assertEqual(config.output, "demo")
        self.assertEqual(config.transfer.timeout, 5)
        self.assertFalse((self.directory / "demo").exists())

    def test_unknown_profile(self):
        with self.assertRaises(ValueError):
            load_settings("unknown")

    def test_invalid_yaml_values(self):
        cases = [
            ("transfer: {limti: 3}", ConfigKeyError),
            ("transfer: {limit: many}", ValidationError),
            ("transfer: {limit: 1, timeout: -1}", ValueError),
            ("transfer: {limit: 1, chunk_size: 0}", ValueError),
            ("transfer: {limit: 1, max_bytes: -2}", ValueError),
            ("transfer: {limit: 1}\nlog_level: typo", ValueError),
            ("transfer: {limit: 1}\noutput: ''", ValueError),
            ("{}", MissingMandatoryValue),
        ]
        for text, error in cases:
            with self.subTest(text=text):
                (self.directory / "dev.yaml").write_text(text, encoding="utf-8")
                with self.assertRaises(error):
                    load_settings("dev", directory=self.directory)

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf.errors import ConfigKeyError, MissingMandatoryValue
from settings import load_settings


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.base = self.folder / "base.yaml"
        self.base.write_text(
            "limit: 5\ntimeout: 12\nmax_mib: 8\noutput: files\nlog_level: INFO\n",
            encoding="utf-8",
        )
        self.dev = self.folder / "dev.yaml"
        self.dev.write_text("limit: 2\n", encoding="utf-8")

    def test_inheritance(self) -> None:
        config = load_settings("dev", directory=self.folder)
        self.assertEqual(config.limit, 2)
        self.assertEqual(config.timeout, 12)
        self.assertEqual(config.max_mib, 8)

    def test_cli_priority(self) -> None:
        config = load_settings("dev", 3, self.folder, self.folder)
        self.assertEqual(config.limit, 3)
        self.assertEqual(Path(config.output), self.folder.resolve())
        self.assertEqual(load_settings("dev", directory=self.folder).limit, 2)

    def test_invalid_values(self) -> None:
        for option in (
            "limit: 0",
            "limit: 101",
            "timeout: -1",
            "max_mib: 0",
            "log_level: BAD",
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                self.dev.write_text(option, encoding="utf-8")
                load_settings("dev", directory=self.folder)

    def test_unknown_key(self) -> None:
        self.dev.write_text("limti: 4", encoding="utf-8")
        with self.assertRaises(ConfigKeyError):
            load_settings("dev", directory=self.folder)

    def test_missing_field(self) -> None:
        self.base.write_text("timeout: 5", encoding="utf-8")
        with self.assertRaises(MissingMandatoryValue):
            load_settings("dev", directory=self.folder)

    def test_invalid_profile(self) -> None:
        with self.assertRaises(ValueError):
            load_settings("unknown")

    def test_project_profiles(self) -> None:
        dev, prod = load_settings("dev"), load_settings("prod")
        self.assertNotEqual(dev.output, prod.output)
        self.assertLess(dev.limit, prod.limit)

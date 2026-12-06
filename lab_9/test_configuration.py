"""Проверки объединения слоёв и проверки параметров."""

import unittest

from omegaconf.errors import ConfigKeyError

from configuration import load_config


class ConfigurationTests(unittest.TestCase):
    def test_profiles_inherit_and_override(self):
        dev = load_config("dev")
        prod = load_config("prod")
        self.assertEqual(dev.paths.csv_file, "urls.csv")
        self.assertEqual(prod.paths.csv_file, "urls.csv")
        self.assertEqual(dev.download.timeout, 30)
        self.assertEqual(prod.download.timeout, 60)
        self.assertEqual(dev.download.concurrency, 3)
        self.assertEqual(prod.download.concurrency, 10)
        self.assertEqual(dev.logging.level, "DEBUG")

    def test_cli_wins_over_profile(self):
        config = load_config("prod", {"download": {"concurrency": 2}})
        self.assertEqual(config.download.concurrency, 2)
        self.assertEqual(config.download.timeout, 60)

    def test_invalid_values_rejected(self):
        for overrides in ({"download": {"concurrency": 0}},
                          {"download": {"timeout": -1}},
                          {"paths": {"output": ""}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                load_config("dev", overrides)
        with self.assertRaises(ConfigKeyError):
            load_config("dev", {"download": {"typo": 1}})
        with self.assertRaises(ValueError):
            load_config("other")


if __name__ == "__main__":
    unittest.main()

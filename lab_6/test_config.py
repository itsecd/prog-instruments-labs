"""Тесты config."""
import os
import json
import pytest
from config import crypto_config as load_crypto_config, save_settings


class TestConfig:
    """Загрузка/сохранение конфигурации."""

    def test_load_crypto_config(self, tmp_dir, crypto_config):
        """Валидный JSON с крипто-параметрами загружается корректно."""
        path = os.path.join(tmp_dir, "crypto.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(crypto_config, f)
        loaded = load_crypto_config(path)
        assert loaded == crypto_config

    def test_save_and_reload_settings(self, tmp_dir):
        """save_settings → файл создаётся и читается обратно."""
        data = {"key1": "value1", "key2": "value2"}
        path = os.path.join(tmp_dir, "settings.json")
        save_settings(data, path)
        assert os.path.exists(path)
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == data
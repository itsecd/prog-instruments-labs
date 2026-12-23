from pathlib import Path

import pytest

from sitepulse_async.config import load_config


CONFIG_DIR = Path(__file__).parent / "config"


def test_dev_config_overrides_base_and_preserves_unset_values():
    config = load_config(CONFIG_DIR / "dev.yaml")

    assert config.monitor.interval_seconds == 10
    assert config.monitor.timeout_seconds == 5
    assert config.monitor.max_concurrency == 5
    assert config.monitor.targets_file == "data/targets.csv"
    assert config.monitor.output_file == "output/status.json"
    assert config.logging.level == "DEBUG"


def test_prod_config_overrides_base_values():
    config = load_config(CONFIG_DIR / "prod.yaml")

    assert config.monitor.interval_seconds == 120
    assert config.monitor.timeout_seconds == 10
    assert config.monitor.max_concurrency == 200
    assert config.monitor.targets_file == "data/targets.csv"
    assert config.monitor.output_file == "output/status.json"
    assert config.logging.level == "WARNING"


def test_load_config_requires_base_yaml(tmp_path):
    environment_config = tmp_path / "dev.yaml"
    environment_config.write_text(
        "monitor:\n  interval_seconds: 10\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="Base config not found"):
        load_config(environment_config)

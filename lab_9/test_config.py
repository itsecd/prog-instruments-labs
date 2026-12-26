from pathlib import Path

import pytest
from config import load_config


def test_dev_profile_merges_base_and_dev_layers() -> None:
    config = load_config("dev", environment={})

    assert config.catalog == Path("track_catalog.csv")
    assert config.output_dir == Path("downloads-dev")
    assert config.concurrency == 2
    assert config.logging_level == "DEBUG"


def test_prod_profile_uses_production_values() -> None:
    config = load_config("prod", environment={})

    assert config.concurrency == 20
    assert config.retries == 3
    assert config.timeout_seconds == 30


def test_environment_and_explicit_overrides_take_precedence() -> None:
    config = load_config(
        "prod",
        environment={"MUSIC_CONCURRENCY": "5", "MUSIC_OUTPUT_DIR": "custom"},
        overrides={"downloader": {"concurrency": 3}},
    )

    assert config.concurrency == 3
    assert config.output_dir == Path("custom")


def test_invalid_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="положительными"):
        load_config("dev", overrides={"downloader": {"concurrency": 0}}, environment={})

    with pytest.raises(ValueError, match="dev или prod"):
        load_config("test", environment={})  # type: ignore[arg-type]

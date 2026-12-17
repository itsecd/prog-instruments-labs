import pytest
from omegaconf.errors import ConfigKeyError

from settings import load_settings


def test_profile_preserves_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_settings("dev", {})
    assert (config.count, config.timeout, config.csv_path) == (
        50,
        5,
        "sample/index.csv",
    )


def test_interpolation_after_override():
    config = load_settings(
        "prod", {"save_path": "custom", "timeout": None, "count": 65}
    )
    assert (config.count, config.timeout, config.csv_path) == (
        65,
        30,
        "custom/index.csv",
    )


def test_unknown_key():
    with pytest.raises(ConfigKeyError):
        load_settings("dev", {"timout": 10})


@pytest.mark.parametrize(
    "options",
    [
        {"count": 49},
        {"count": 1001},
        {"timeout": 0},
        {"min_duration": -1},
        {"chunk_size": 0},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        load_settings("prod", options)

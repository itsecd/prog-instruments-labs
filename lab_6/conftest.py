"""Shared fixtures for the unit tests."""

import logging
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from config import APP_NAME  # noqa: E402


@pytest.fixture(autouse=True)
def reset_app_logger() -> Iterator[None]:
    """Remove handlers installed by setup_logging after every test."""
    yield
    logger = logging.getLogger(APP_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the test in an empty directory, the scripts use relative paths."""
    monkeypatch.chdir(tmp_path)
    return tmp_path

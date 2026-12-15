"""Shared fixtures; tests can also be collected from the repository root."""

import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Make application imports independent of the working directory in CI.
sys.path.insert(0, str(ROOT))


@pytest.fixture
def make_card():
    def factory(sku="AB-1234", price="1 250,50 ₽", name="Товар", availability="В наличии"):
        return (
            f'<article class="product"><h2>{name}</h2>'
            f'<span class="sku">{sku}</span><span class="price">{price}</span>'
            f'<span class="availability">{availability}</span></article>'
        )
    return factory


@pytest.fixture
def catalog_path():
    return ROOT / "data" / "catalog.html"


@pytest.fixture
def isolated_logger():
    """Restore global logger state even if a test fails."""
    logger = logging.getLogger("catalog_parser")
    handlers = logger.handlers[:]
    level, propagate = logger.level, logger.propagate
    # Keep existing handlers out of configure_logging's close loop.
    for handler in handlers:
        logger.removeHandler(handler)
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
    try:
        yield logger
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        for handler in handlers:
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate

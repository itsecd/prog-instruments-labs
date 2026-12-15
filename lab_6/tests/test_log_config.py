"""Tests for application logging configuration and handler replacement."""

import logging
from logging.handlers import RotatingFileHandler

from catalog_parser.log_config import configure_logging


def test_configure_replaces_handlers(tmp_path, isolated_logger):
    logger = isolated_logger
    first, second = tmp_path / "first.log", tmp_path / "second.log"
    configure_logging("DEBUG", first)
    old_handlers = logger.handlers[:]
    logger.debug("first-event")
    configure_logging("WARNING", second)
    logger.info("filtered-event")
    logger.warning("second-event")
    assert len(logger.handlers) == 2
    assert not any(handler in logger.handlers for handler in old_handlers)
    assert all(handler.level == logging.WARNING for handler in logger.handlers)
    assert logger.propagate is False
    assert "first-event" in first.read_text(encoding="utf-8")
    assert "second-event" not in first.read_text(encoding="utf-8")
    text = second.read_text(encoding="utf-8")
    assert "second-event" in text and "filtered-event" not in text


def test_rotation_configuration(tmp_path, isolated_logger):
    path = tmp_path / "events.log"
    configure_logging("INFO", path)
    handler = next(h for h in isolated_logger.handlers if isinstance(h, RotatingFileHandler))
    assert handler.maxBytes == 1_000_000
    assert handler.backupCount == 3
    # Lower the limit in the test to trigger a real rollover without huge files.
    handler.maxBytes = 200
    for _ in range(5):
        isolated_logger.info("x" * 150)
    assert path.exists() and (tmp_path / "events.log.1").exists()
    assert not (tmp_path / "events.log.4").exists()

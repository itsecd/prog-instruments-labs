import logging
from pathlib import Path

import pytest

from lab_5.organizer.app import organize
from lab_5.organizer.config import ConfigurationError, load_config


def config(dry_run=False, on_conflict="rename"):
    return {
        "paths": {"source": "inbox", "destination": "sorted"},
        "behavior": {"dry_run": dry_run, "on_conflict": on_conflict},
        "rules": {"documents": [".txt"]},
        "logging": {"level": "DEBUG"},
    }


def test_start_and_finish_events(tmp_path, caplog):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "a.txt").write_text("a")
    with caplog.at_level(logging.INFO):
        assert organize(config(), root=tmp_path) == {"moved": 1, "skipped": 0, "planned": 0}
    assert "Organizer started" in caplog.text
    assert "Moved:" in caplog.text
    assert "Organizer finished" in caplog.text


def test_dry_run_event(tmp_path, caplog):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "a.txt").write_text("a")
    with caplog.at_level(logging.INFO):
        result = organize(config(dry_run=True), root=tmp_path)
    assert result["planned"] == 1
    assert "DRY RUN:" in caplog.text
    assert (tmp_path / "inbox" / "a.txt").exists()


def test_conflict_skip_logged(tmp_path, caplog):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "a.txt").write_text("fresh")
    (tmp_path / "sorted" / "documents").mkdir(parents=True)
    (tmp_path / "sorted" / "documents" / "a.txt").write_text("existing")
    with caplog.at_level(logging.INFO):
        result = organize(config(on_conflict="skip"), root=tmp_path)
    assert result["skipped"] == 1
    assert "Skipping existing file" in caplog.text


def test_conflict_rename_logged(tmp_path, caplog):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "a.txt").write_text("fresh")
    (tmp_path / "sorted" / "documents").mkdir(parents=True)
    (tmp_path / "sorted" / "documents" / "a.txt").write_text("existing")
    with caplog.at_level(logging.WARNING):
        result = organize(config(), root=tmp_path)
    assert result["moved"] == 1
    assert "Name conflict" in caplog.text
    assert (tmp_path / "sorted" / "documents" / "a_1.txt").exists()


def test_source_missing_logged(tmp_path, caplog):
    with caplog.at_level(logging.ERROR), pytest.raises(ConfigurationError):
        organize(config(), root=tmp_path)
    assert "Source directory missing" in caplog.text


def test_debug_categories(tmp_path, caplog):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "notes.bin").write_text("x")
    with caplog.at_level(logging.DEBUG):
        organize(config(dry_run=True), root=tmp_path)
    assert "Categorized notes.bin as other" in caplog.text


def test_config_loading_logs(caplog):
    with caplog.at_level(logging.INFO):
        loaded = load_config("dev")
    assert loaded["behavior"]["dry_run"] is True
    assert "Loading config:" in caplog.text

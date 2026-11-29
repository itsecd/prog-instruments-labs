"""Тесты настройки логирования и фильтрации конфиденциальных данных."""

import logging
from pathlib import Path

from logger_setup import setup_logging
from track_sync_service import StorageClient, TrackSyncService, TrackTask


def test_logging_writes_events_and_masks_tokens(tmp_path: Path) -> None:
    log_file = tmp_path / "test_sync.log"
    setup_logging(log_file=log_file, level=logging.DEBUG)

    storage = StorageClient(
        endpoint_url="https://example.supabase.co",
        api_token="super-secret-token-999",
        dry_run=True,
    )
    service = TrackSyncService(work_dir=tmp_path / "work", storage=storage)

    ok_result = service.process_task(
        TrackTask(
            1,
            "https://youtu.be/dQw4w9WgXcQ",
            "OG Buda - Дофамин",
            "http://bad.url/1.jpg",
        )
    )
    bad_result = service.process_task(TrackTask(2, "not-a-url", "Broken"))

    assert ok_result is not None
    assert bad_result is None
    assert log_file.exists()

    log_text = log_file.read_text(encoding="utf-8")
    assert "INFO" in log_text
    assert "WARNING" in log_text
    assert "ERROR" in log_text
    assert "DEBUG" in log_text
    assert "super-secret-token-999" not in log_text
    assert "***REDACTED***" in log_text

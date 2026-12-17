import logging
from unittest.mock import Mock

import requests

import downloader
import parser_module


def test_download_error_does_not_log_url(caplog, tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.Timeout("private")))
    assert (
        downloader.download_files(["https://example.org/private"], str(tmp_path)) == []
    )
    assert "Timeout" in caplog.text
    assert "private" not in caplog.text


def test_csv_error(caplog, tmp_path):
    assert not downloader.create_csv([], str(tmp_path))
    assert caplog.records[-1].exc_info


def test_csv_success(caplog, tmp_path):
    with caplog.at_level(logging.INFO):
        assert downloader.create_csv(["track.mp3"], str(tmp_path / "index.csv"))
    assert "строк данных: 1" in caplog.text


def test_category_error(caplog, monkeypatch):
    monkeypatch.setattr(parser_module, "CATEGORIES", ["urban"])
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.ConnectionError()))
    assert parser_module.collect_audio_links(5, 1) == []
    assert caplog.records[-1].levelno == logging.WARNING
    assert "urban" in caplog.text

from __future__ import annotations

import io
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch
import asyncio
import aiohttp

from sitepulse_async.monitor import check_one, check_all
import sitepulse_async.monitor as async_monitor
import pytest

from sitepulse_async.core import CheckResult, Target, is_success_status
from lab_4.after_refactoring import request_site
from lab_5.legacy_monitor import LegacyTarget, perform_request
from lab_8.sitepulse_async.monitor import parse_targets


@pytest.mark.parametrize(
    ("status", "expected"),
    [(200, True), (204, True), (301, True), (399, True), (400, False), (503, False)],
)
def test_success_status_boundaries(status: int, expected: bool) -> None:
    assert is_success_status(status) is expected


def test_check_result_availability_property() -> None:
    target = Target("sample", "https://example.org")
    assert CheckResult(target, 200, 1.5).is_available
    assert not CheckResult(target, 503, 1.5).is_available
    assert not CheckResult(target, None, 1.5, "offline").is_available


def test_parse_targets_reads_semicolon_csv(tmp_path: Path) -> None:
    csv_file = tmp_path / "targets.csv"
    csv_file.write_text("name;url\nsite;https://example.org\n", encoding="utf-8")
    targets = parse_targets(csv_file)
    assert len(targets) == 1
    assert targets[0].name == "site"
    assert targets[0].url == "https://example.org"


def test_parse_targets_rejects_invalid_scheme(tmp_path: Path) -> None:
    csv_file = tmp_path / "targets.csv"
    csv_file.write_text("name;url\nsite;ftp://example.org\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid URL"):
        parse_targets(csv_file)


def test_parse_targets_requires_columns(tmp_path: Path) -> None:
    csv_file = tmp_path / "targets.csv"
    csv_file.write_text("title;address\nx;y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        parse_targets(csv_file)


@patch("lab_4.after_refactoring.urllib.request.urlopen")
def test_refactored_request_success(mock_urlopen: MagicMock) -> None:
    response = MagicMock()
    response.status = 200
    response.read.return_value = b"hello"
    mock_urlopen.return_value.__enter__.return_value = response
    result = request_site("https://example.org")
    assert result.status == "UP"
    assert result.body_size == 5
    mock_urlopen.assert_called_once()


@patch("lab_4.after_refactoring.urllib.request.urlopen")
def test_refactored_request_handles_network_error(mock_urlopen: MagicMock) -> None:
    mock_urlopen.side_effect = urllib.error.URLError("offline")
    result = request_site("https://example.org")
    assert result.status == "DOWN"
    assert "offline" in (result.error or "")


@patch("lab_5.legacy_monitor.urllib.request.urlopen")
def test_legacy_monitor_handles_http_error(mock_urlopen: MagicMock) -> None:
    mock_urlopen.side_effect = urllib.error.HTTPError(
        "https://example.org", 503, "unavailable", {}, io.BytesIO()
    )
    result = perform_request(LegacyTarget("sample", "https://example.org"), 1)
    assert result.status_code == 503
    assert result.ok is False


def test_validate_csv_sample_has_invalid_cells() -> None:
    from lab_3.validate_catalog import validate_csv

    assert validate_csv("lab_3/data/targets.csv")


def test_regex_extracts_html_links() -> None:
    from lab_3.extract_links import extract_links

    assert extract_links('<a href="https://example.org">x</a>') == [
        "https://example.org"
    ]

class FakeResponse:
    def __init__(self, status=200, body=b"hello"):
        self.status = status
        self.headers = {"Server": "TestServer"}
        self.body = body

    async def read(self):
        await asyncio.sleep(0.01)
        return self.body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None


class FakeRequest:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error

    async def __aenter__(self):
        if self.error:
            raise self.error
        return self.response

    async def __aexit__(self, *args):
        return None


class FakeSession:
    def __init__(self):
        self.active = 0
        self.max_active = 0

    def get(self, url):
        return FakeTrackedRequest(self)


class FakeTrackedRequest:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        self.session.active += 1
        self.session.max_active = max(
            self.session.max_active,
            self.session.active,
        )
        await asyncio.sleep(0.01)
        return FakeResponse()

    async def __aexit__(self, *args):
        self.session.active -= 1
        return None


def test_check_one_success():
    target = Target("sample", "https://example.org")

    class Session:
        def get(self, url):
            return FakeRequest(FakeResponse(200, b"hello"))

    result = asyncio.run(
        check_one(Session(), target, asyncio.Semaphore(1))
    )

    assert result.status_code == 200
    assert result.is_available is True
    assert result.content_length == 5
    assert result.server == "TestServer"
    assert result.error is None


def test_check_one_handles_network_error():
    target = Target("sample", "https://example.org")

    class Session:
        def get(self, url):
            return FakeRequest(error=aiohttp.ClientError("offline"))

    result = asyncio.run(
        check_one(Session(), target, asyncio.Semaphore(1))
    )

    assert result.status_code is None
    assert result.is_available is False
    assert "offline" in result.error


def test_check_all_respects_concurrency(monkeypatch):
    fake_session = FakeSession()

    class FakeClientSession:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return fake_session

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        async_monitor.aiohttp,
        "ClientSession",
        FakeClientSession,
    )

    targets = [
        Target(f"site{i}", f"https://example{i}.org")
        for i in range(5)
    ]

    results = asyncio.run(
        check_all(targets, max_concurrency=2)
    )

    assert len(results) == 5
    assert all(result.status_code == 200 for result in results)
    assert fake_session.max_active <= 2


def test_check_all_rejects_invalid_concurrency():
    with pytest.raises(ValueError, match="max_concurrency"):
        asyncio.run(
            check_all([], max_concurrency=0)
        )

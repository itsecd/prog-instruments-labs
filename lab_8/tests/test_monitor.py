import asyncio
import csv
import json

import aiohttp
import pytest

from lab_8.monitor import CheckResult, check_all, check_one, read_urls, save_report, summarize, validate_url


class FakeResponse:
    def __init__(self, status):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def read(self):
        return b"ok"


class FakeSession:
    def __init__(self, status=200):
        self.status = status

    def get(self, url, **kwargs):
        return FakeResponse(self.status)


@pytest.mark.parametrize("url", ["http://example.com", "https://example.org/path?q=1"])
def test_validate_url(url):
    assert validate_url(url) == url


@pytest.mark.parametrize("url", ["ftp://example.com", "example.com", "https://", "https://user:pw@example.com"])
def test_reject_bad_urls(url):
    with pytest.raises(ValueError):
        validate_url(url)


def test_read_urls(tmp_path):
    path = tmp_path / "sites.csv"
    path.write_text("url,comment\nhttps://example.com,ok\n", encoding="utf-8")
    assert read_urls(path) == ["https://example.com"]


def test_reject_wrong_header(tmp_path):
    path = tmp_path / "sites.csv"
    path.write_text("domain\nexample.com\n", encoding="utf-8")
    with pytest.raises(ValueError, match="url"):
        read_urls(path)


@pytest.mark.asyncio
async def test_success():
    result = await check_one(FakeSession(200), "https://example.com", asyncio.Semaphore(1))
    assert result.ok and result.status == 200 and result.error is None


@pytest.mark.asyncio
async def test_http_failure():
    result = await check_one(FakeSession(503), "https://example.com", asyncio.Semaphore(1))
    assert not result.ok and result.status == 503


@pytest.mark.asyncio
async def test_network_failure():
    class BadSession:
        def get(self, *args, **kwargs):
            raise aiohttp.ClientConnectionError("test connection failed")

    result = await check_one(BadSession(), "https://example.com", asyncio.Semaphore(1))
    assert not result.ok and result.status is None
    assert result.error == "ClientConnectionError"


@pytest.mark.asyncio
async def test_check_all_validation():
    with pytest.raises(ValueError, match="concurrency"):
        await check_all(["https://example.com"], concurrency=0)
    with pytest.raises(ValueError, match="timeout"):
        await check_all(["https://example.com"], timeout_seconds=0)


@pytest.mark.asyncio
async def test_check_all_concurrency(monkeypatch):
    active = 0
    max_active = 0

    async def fake_one(session, url, sem):
        nonlocal active, max_active
        async with sem:
            active += 1
            max_active = max(active, max_active)
            await asyncio.sleep(0.01)
            active -= 1
            return CheckResult(url, True, 200, 10, None)

    monkeypatch.setattr("lab_8.monitor.check_one", fake_one)
    results = await check_all(["https://example.com"] * 8, concurrency=2)
    assert len(results) == 8
    assert max_active == 2


def test_json_report(tmp_path):
    results = [CheckResult("https://a.test", True, 200, 12, None), CheckResult("https://b.test", False, None, 15, "TimeoutError")]
    path = tmp_path / "output.json"
    save_report(results, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[0]["status"] == 200
    assert summarize(results) == {"total": 2, "ok": 1, "failed": 1}

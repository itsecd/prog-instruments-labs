from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from sitepulse_async.core import CheckResult, Target
import sitepulse_async.monitor as monitor


def test_parse_targets_reads_optional_telegram_chat_id(tmp_path: Path) -> None:
    csv_path = tmp_path / "targets.csv"
    csv_path.write_text(
        "name;url;telegram_chat_id\nPython;https://python.org;123456\n",
        encoding="utf-8",
    )

    targets = monitor.parse_targets(csv_path)

    assert targets == [Target("Python", "https://python.org", "123456")]


def test_parse_targets_rejects_invalid_url(tmp_path: Path) -> None:
    csv_path = tmp_path / "targets.csv"
    csv_path.write_text("name;url\nBroken;ftp://example.org\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid URL"):
        monitor.parse_targets(csv_path)


def test_monitor_sends_alert_after_availability_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = Target("Python", "https://python.org", "123456")
    available = CheckResult(target, 200, 10.0)
    unavailable = CheckResult(target, 502, 12.0)
    check_results = iter(([available], [unavailable]))

    async def fake_check_all(*args, **kwargs):
        return next(check_results)

    class StopMonitoring(Exception):
        pass

    sleep_calls = 0

    async def stop_after_second_cycle(_interval: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 2:
            raise StopMonitoring

    send_alert = AsyncMock()
    monkeypatch.setattr(monitor, "check_all", fake_check_all)
    monkeypatch.setattr(monitor, "send_telegram_alert", send_alert)
    monkeypatch.setattr(monitor.asyncio, "sleep", stop_after_second_cycle)

    async def run_monitor() -> None:
        with pytest.raises(StopMonitoring):
            await monitor.monitor_periodically(
                targets=[target],
                interval_seconds=1,
                timeout_seconds=2,
                max_concurrency=2,
                output_path=tmp_path / "status.json",
                telegram_bot_token="test-token",
            )

    asyncio.run(run_monitor())

    send_alert.assert_awaited_once()
    args = send_alert.await_args.args
    assert args[0] == "123456"
    assert "Python" in args[1]
    assert "недоступен" in args[1]
    assert args[2] == "test-token"


def test_monitor_rejects_non_positive_interval(tmp_path: Path) -> None:
    async def run() -> None:
        await monitor.monitor_periodically([], 0, 1, 1, tmp_path / "status.json")

    with pytest.raises(ValueError, match="interval_seconds"):
        asyncio.run(run())


def test_check_one_returns_http_metadata() -> None:
    class FakeResponse:
        status = 200
        headers = {"Server": "test-server"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def read(self):
            return b"hello"

    class FakeSession:
        def get(self, _url):
            return FakeResponse()

    result = asyncio.run(
        monitor.check_one(
            FakeSession(), Target("Test", "https://example.org"), asyncio.Semaphore(1)
        )
    )

    assert result.status_code == 200
    assert result.is_available is True
    assert result.server == "test-server"
    assert result.content_length == 5


def test_check_one_converts_network_error_to_result() -> None:
    import aiohttp

    class FakeSession:
        def get(self, _url):
            raise aiohttp.ClientConnectionError("connection failed")

    result = asyncio.run(
        monitor.check_one(
            FakeSession(), Target("Test", "https://example.org"), asyncio.Semaphore(1)
        )
    )

    assert result.status_code is None
    assert result.is_available is False
    assert "ClientConnectionError" in (result.error or "")

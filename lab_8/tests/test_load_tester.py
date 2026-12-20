"""Tests for the asynchronous HTTP/HTTPS load tester (Lab 8)."""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from aiohttp import web

from load_tester import (
    LoadTestConfig,
    compute_latency_stats,
    format_report,
    main,
    percentile,
    run_load_test,
)


def _with_server(
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    coro_fn: Callable[[str], Awaitable[None]],
) -> None:
    async def runner() -> None:
        app = web.Application()
        app.router.add_get("/", handler)
        app_runner = web.AppRunner(app)
        await app_runner.setup()
        site = web.TCPSite(app_runner, "127.0.0.1", 0)
        await site.start()
        try:
            assert site._server is not None
            port = site._server.sockets[0].getsockname()[1]
            await coro_fn(f"http://127.0.0.1:{port}/")
        finally:
            await app_runner.cleanup()

    asyncio.run(runner())


def test_percentile_and_latency_stats() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 0) == 10.0
    assert percentile(values, 50) == 30.0
    assert percentile(values, 75) == 40.0
    assert percentile(values, 100) == 50.0
    assert compute_latency_stats([]) is None

    stats = compute_latency_stats(values)
    assert stats is not None
    assert stats.min_ms == 10.0
    assert stats.max_ms == 50.0
    assert stats.mean_ms == pytest.approx(30.0)


def test_load_test_all_200_ok() -> None:
    async def ok_handler(_req: web.Request) -> web.Response:
        return web.Response(status=200, text="hello")

    async def check(url: str) -> None:
        report = await run_load_test(
            LoadTestConfig(url=url, rps=20, duration=0.5, wait_timeout=1.0)
        )
        assert report.total_sent == 10
        assert report.completed_ok == 10
        assert report.failed == 0
        assert report.status_distribution == {200: 10}
        assert report.latency is not None
        text = format_report(report)
        assert "=== Request Summary ===" in text
        assert "=== Response Time (ms) ===" in text
        assert "200 OK:" in text

    _with_server(ok_handler, check)


def test_load_test_classifies_301_and_500() -> None:
    seq = iter([200, 301, 500, 200])

    async def mixed_handler(_req: web.Request) -> web.Response:
        code = next(seq)
        headers = {"Location": "/dest"} if code == 301 else {}
        return web.Response(status=code, text="x", headers=headers)

    async def check(url: str) -> None:
        report = await run_load_test(
            LoadTestConfig(url=url, rps=20, duration=0.2, wait_timeout=1.0)
        )
        assert report.total_sent == 4
        assert report.completed_ok == 3
        assert report.failed == 1
        assert report.http_5xx_errors == 1
        assert report.status_distribution == {200: 2, 301: 1, 500: 1}

    _with_server(mixed_handler, check)


def test_load_test_cancels_slow_requests_on_wait_timeout() -> None:
    async def slow_handler(_req: web.Request) -> web.Response:
        await asyncio.sleep(5.0)
        return web.Response(status=200, text="slow")

    async def check(url: str) -> None:
        report = await run_load_test(
            LoadTestConfig(url=url, rps=10, duration=0.3, wait_timeout=0.15)
        )
        assert report.total_sent == 3
        assert report.timeout_errors == 3
        assert report.completed_ok == 0
        assert "Timeouts:" in format_report(report)

    _with_server(slow_handler, check)


def test_load_test_reports_connection_errors() -> None:
    # Reserve and immediately release an ephemeral port so nothing listens on it.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    report = asyncio.run(
        run_load_test(
            LoadTestConfig(
                url=f"http://127.0.0.1:{closed_port}/",
                rps=10,
                duration=0.2,
                wait_timeout=5.0,
                request_timeout=5.0,
            )
        )
    )
    assert report.total_sent == 2
    assert report.connection_errors == 2
    assert report.failed == 2


def test_cli_demo_mode_writes_json_report(tmp_path: Path) -> None:
    json_out = tmp_path / "report.json"
    exit_code = main(
        [
            "--demo",
            "--rps",
            "20",
            "--duration",
            "0.5",
            "--wait-timeout",
            "0.4",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["total_sent"] == 10
    assert payload["completed_ok"] + payload["failed"] == 10

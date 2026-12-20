"""Asynchronous HTTP/HTTPS load tester built with asyncio and aiohttp.

Features:
- Evenly paced RPS request scheduling using ``time.monotonic()``
- Bounded concurrency via ``asyncio.Semaphore`` and ``aiohttp.TCPConnector``
- Graceful waiting window (``wait_timeout``) followed by task cancellation
- Latency percentiles (min, max, mean, median, p75, p90, p95, p99)
- Status code distribution & error breakdown (timeout / connection / 5xx)
- Optional embedded ``--demo`` aiohttp.web server for safe local testing
- Optional JSON report export (``--json-out``)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import aiohttp
from aiohttp import web

ErrorKind = Literal["timeout", "connection", "http_5xx"]

STATUS_LABELS: dict[int, str] = {
    200: "OK",
    201: "Created",
    204: "No Content",
    301: "Redirect",
    302: "Found",
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    429: "Too Many Requests",
    500: "Server Err",
    502: "Bad Gateway",
    503: "Service Unavail",
    504: "Gateway Timeout",
}


@dataclass(frozen=True)
class LoadTestConfig:
    """Configuration for a load testing run."""

    url: str
    rps: float = 20.0
    duration: float = 3.0
    wait_timeout: float = 2.0
    concurrency: int = 100
    request_timeout: float | None = None
    follow_redirects: bool = False


@dataclass(frozen=True)
class RequestResult:
    """Outcome of a single asynchronous HTTP request."""

    status: int | None
    latency_ms: float | None
    error_kind: ErrorKind | None = None
    error_detail: str | None = None


@dataclass(frozen=True)
class LatencyStats:
    """Aggregated response latency metrics in milliseconds."""

    min_ms: float
    max_ms: float
    mean_ms: float
    median_ms: float
    p75_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float


@dataclass(frozen=True)
class LoadTestReport:
    """Full aggregated summary of a load test execution."""

    url: str
    duration: float
    rps: float
    wait_timeout: float
    total_sent: int
    completed_ok: int
    failed: int
    timeout_errors: int
    connection_errors: int
    http_5xx_errors: int
    latency: LatencyStats | None
    status_distribution: dict[int, int]


def percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) from sorted values."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty list")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def compute_latency_stats(latencies_ms: list[float]) -> LatencyStats | None:
    """Build latency summary metrics from raw millisecond durations."""
    if not latencies_ms:
        return None
    ordered = sorted(latencies_ms)
    return LatencyStats(
        min_ms=ordered[0],
        max_ms=ordered[-1],
        mean_ms=statistics.fmean(ordered),
        median_ms=percentile(ordered, 50),
        p75_ms=percentile(ordered, 75),
        p90_ms=percentile(ordered, 90),
        p95_ms=percentile(ordered, 95),
        p99_ms=percentile(ordered, 99),
    )


def aggregate_results(
    config: LoadTestConfig,
    results: list[RequestResult],
) -> LoadTestReport:
    """Aggregate per-request outcomes into a structured report."""
    completed_ok = 0
    timeout_errors = 0
    connection_errors = 0
    http_5xx_errors = 0
    latencies: list[float] = []
    status_counts: Counter[int] = Counter()

    for res in results:
        if res.status is not None:
            status_counts[res.status] += 1
        if res.error_kind == "timeout":
            timeout_errors += 1
        elif res.error_kind == "connection":
            connection_errors += 1
        elif res.error_kind == "http_5xx":
            http_5xx_errors += 1
            if res.latency_ms is not None:
                latencies.append(res.latency_ms)
        else:
            completed_ok += 1
            if res.latency_ms is not None:
                latencies.append(res.latency_ms)

    failed = timeout_errors + connection_errors + http_5xx_errors
    return LoadTestReport(
        url=config.url,
        duration=config.duration,
        rps=config.rps,
        wait_timeout=config.wait_timeout,
        total_sent=len(results),
        completed_ok=completed_ok,
        failed=failed,
        timeout_errors=timeout_errors,
        connection_errors=connection_errors,
        http_5xx_errors=http_5xx_errors,
        latency=compute_latency_stats(latencies),
        status_distribution=dict(sorted(status_counts.items())),
    )


async def send_single_request(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    config: LoadTestConfig,
) -> RequestResult:
    """Execute one bounded HTTP GET request and classify its outcome."""
    async with semaphore:
        started = time.monotonic()
        try:
            async with session.get(
                config.url,
                allow_redirects=config.follow_redirects,
            ) as response:
                await response.read()
                elapsed_ms = (time.monotonic() - started) * 1000.0
                if response.status >= 500:
                    return RequestResult(
                        status=response.status,
                        latency_ms=elapsed_ms,
                        error_kind="http_5xx",
                    )
                return RequestResult(status=response.status, latency_ms=elapsed_ms)
        except TimeoutError:
            return RequestResult(
                status=None,
                latency_ms=None,
                error_kind="timeout",
                error_detail="Request timed out",
            )
        except aiohttp.ClientError as exc:
            return RequestResult(
                status=None,
                latency_ms=None,
                error_kind="connection",
                error_detail=str(exc),
            )


async def run_load_test(config: LoadTestConfig) -> LoadTestReport:
    """Schedule evenly spaced HTTP requests and collect the summary report."""
    if config.rps <= 0:
        raise ValueError("rps must be positive")
    if config.duration <= 0:
        raise ValueError("duration must be positive")
    if config.wait_timeout < 0:
        raise ValueError("wait_timeout must be non-negative")
    if config.concurrency <= 0:
        raise ValueError("concurrency must be positive")

    total_to_send = max(1, round(config.rps * config.duration))
    interval = 1.0 / config.rps
    semaphore = asyncio.Semaphore(config.concurrency)
    connector = aiohttp.TCPConnector(limit=config.concurrency, force_close=False)
    timeout = (
        aiohttp.ClientTimeout(total=config.request_timeout)
        if config.request_timeout is not None
        else aiohttp.ClientTimeout(total=None)
    )

    tasks: list[asyncio.Task[RequestResult]] = []
    start_time = time.monotonic()

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        for index in range(total_to_send):
            scheduled = start_time + index * interval
            delay = scheduled - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(
                asyncio.create_task(send_single_request(session, semaphore, config))
            )

        done, pending = await asyncio.wait(tasks, timeout=config.wait_timeout)
        results: list[RequestResult] = []
        for task in done:
            results.append(task.result())

        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for _ in pending:
                results.append(
                    RequestResult(
                        status=None,
                        latency_ms=None,
                        error_kind="timeout",
                        error_detail="Exceeded wait_timeout after test duration",
                    )
                )

    return aggregate_results(config, results)


def format_report(report: LoadTestReport) -> str:
    """Format the load test report into human-readable text."""
    lines = [
        f"Target URL: {report.url}",
        (
            f"Test duration: {report.duration:g}s, RPS: {report.rps:g} "
            f"(total {report.total_sent} requests)"
        ),
        f"Timeout for responses: {report.wait_timeout:g}s",
        "",
        "=== Request Summary ===",
        f"Total requests sent:    {report.total_sent}",
        f"Completed successfully: {report.completed_ok}",
        f"Failed requests:        {report.failed}",
        f"- Timeout errors:       {report.timeout_errors}",
        f"- Connection errors:    {report.connection_errors}",
        f"- HTTP errors (5xx):    {report.http_5xx_errors}",
    ]

    if report.latency is not None:
        lat = report.latency
        lines.extend(
            [
                "",
                "=== Response Time (ms) ===",
                f"Min:     {lat.min_ms:.1f}",
                f"Max:     {lat.max_ms:.1f}",
                f"Mean:    {lat.mean_ms:.1f}",
                f"Median:  {lat.median_ms:.1f}",
                f"p75:     {lat.p75_ms:.1f}",
                f"p90:     {lat.p90_ms:.1f}",
                f"p95:     {lat.p95_ms:.1f}",
                f"p99:     {lat.p99_ms:.1f}",
            ]
        )

    lines.extend(["", "=== Status Code Distribution ==="])
    for code, count in report.status_distribution.items():
        label = STATUS_LABELS.get(code, "")
        suffix = f" {label}" if label else ""
        lines.append(f"{code}{suffix}:".ljust(20) + f"{count}")
    if report.timeout_errors:
        lines.append("Timeouts:".ljust(20) + f"{report.timeout_errors}")
    if report.connection_errors:
        lines.append("Conn errors:".ljust(20) + f"{report.connection_errors}")

    return "\n".join(lines)


def _create_demo_app() -> web.Application:
    """Build a deterministic embedded server returning 200, 301, 500, and slow."""
    counter = 0

    async def handler(_request: web.Request) -> web.StreamResponse:
        nonlocal counter
        counter += 1
        bucket = counter % 20
        if bucket == 0:
            await asyncio.sleep(5.0)
            return web.Response(status=200, text="too slow")
        if bucket == 10:
            return web.Response(status=500, text="simulated server error")
        if bucket == 5:
            return web.Response(status=301, headers={"Location": "/new"})
        await asyncio.sleep(0.015 + (counter % 5) * 0.008)
        return web.Response(status=200, text="ok")

    app = web.Application()
    app.router.add_get("/", handler)
    return app


async def run_demo(config: LoadTestConfig) -> LoadTestReport:
    """Launch an embedded aiohttp server on localhost and load-test it."""
    app = _create_demo_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        demo_config = LoadTestConfig(
            url=f"http://127.0.0.1:{port}/",
            rps=config.rps,
            duration=config.duration,
            wait_timeout=config.wait_timeout,
            concurrency=config.concurrency,
            request_timeout=config.request_timeout,
            follow_redirects=config.follow_redirects,
        )
        return await run_load_test(demo_config)
    finally:
        await runner.cleanup()


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Asynchronous HTTP/HTTPS load tester (Lab 8)."
    )
    parser.add_argument("--url", help="Target HTTP/HTTPS URL.")
    parser.add_argument("--rps", type=float, default=20.0, help="Requests per second.")
    parser.add_argument(
        "--duration", type=float, default=3.0, help="Test duration in seconds."
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=2.0,
        help="Wait time (seconds) for in-flight responses after duration.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=100,
        help="Maximum concurrent in-flight requests.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--follow-redirects",
        action="store_true",
        help="Follow HTTP 3xx redirects instead of recording them directly.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save the aggregated report as JSON.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run against a local embedded aiohttp.web server (200/301/500/slow).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.demo and not args.url:
        parser.error("Either --url or --demo must be specified.")

    config = LoadTestConfig(
        url=args.url or "http://127.0.0.1/",
        rps=args.rps,
        duration=args.duration,
        wait_timeout=args.wait_timeout,
        concurrency=args.concurrency,
        request_timeout=args.request_timeout,
        follow_redirects=args.follow_redirects,
    )
    report = asyncio.run(run_demo(config) if args.demo else run_load_test(config))
    print(format_report(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

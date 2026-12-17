"""Async load tester for HTTP/HTTPS endpoints.

Generates a constant request rate (RPS) for a fixed duration using asyncio
and aiohttp, then aggregates latency and status-code statistics.
"""
import argparse
import asyncio
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import aiohttp


@dataclass
class RequestResult:
    """Outcome of a single HTTP request."""
    status: Optional[int] = None
    elapsed_ms: Optional[float] = None
    error: Optional[str] = None


@dataclass
class TestReport:
    """Aggregated statistics for a load-test run."""
    url: str
    rps: int
    duration: int
    wait_timeout: int
    total_sent: int = 0
    completed_ok: int = 0
    failed_total: int = 0
    timeout_errors: int = 0
    connection_errors: int = 0
    http_5xx_errors: int = 0
    latencies: list[float] = field(default_factory=list)
    statuses: Counter = field(default_factory=Counter)

    def add(self, result: RequestResult) -> None:
        """Merge one request result into the report."""
        self.total_sent += 1
        if result.error == "timeout":
            self.failed_total += 1
            self.timeout_errors += 1
            self.statuses["Timeouts"] += 1
        elif result.error == "connection":
            self.failed_total += 1
            self.connection_errors += 1
            self.statuses["Connection Errors"] += 1
        elif result.status is not None and result.status >= 500:
            self.failed_total += 1
            self.http_5xx_errors += 1
            self.statuses[f"{result.status} Server Err"] += 1
            if result.elapsed_ms is not None:
                self.latencies.append(result.elapsed_ms)
        elif result.status is not None:
            self.completed_ok += 1
            self.statuses[f"{result.status} {_status_phrase(result.status)}"] += 1
            if result.elapsed_ms is not None:
                self.latencies.append(result.elapsed_ms)

    def render(self) -> str:
        """Return a human-readable summary."""
        lines = [
            f"Target URL: {self.url}",
            f"Test duration: {self.duration}s, RPS: {self.rps} "
            f"(total {self.rps * self.duration} requests)",
            f"Timeout for responses: {self.wait_timeout}s",
            "",
            "=== Request Summary ===",
            f"Total requests sent:    {self.total_sent}",
            f"Completed successfully:  {self.completed_ok}",
            f"Failed requests:      {self.failed_total}",
            f"- Timeout errors:     {self.timeout_errors}",
            f"- Connection errors:  {self.connection_errors}",
            f"- HTTP errors (5xx):  {self.http_5xx_errors}",
            "",
            "=== Response Time (ms) ===",
        ]
        if self.latencies:
            lat = sorted(self.latencies)
            lines += [
                f"Min:    {lat[0]:.1f}",
                f"Max:    {lat[-1]:.1f}",
                f"Mean:   {statistics.mean(lat):.1f}",
                f"Median: {_percentile(lat, 50):.1f}",
                f"p75:    {_percentile(lat, 75):.1f}",
                f"p90:    {_percentile(lat, 90):.1f}",
                f"p95:    {_percentile(lat, 95):.1f}",
                f"p99:    {_percentile(lat, 99):.1f}",
            ]
        else:
            lines.append("No successful responses.")
        lines += ["", "=== Status Code Distribution ==="]
        for key, count in self.statuses.most_common():
            lines.append(f"{key:<16}{count}")
        return "\n".join(lines)


def _status_phrase(code: int) -> str:
    """Map a few common HTTP status codes to phrases."""
    phrases = {
        200: "OK", 201: "Created", 204: "No Content",
        301: "Redirect", 302: "Found", 400: "Bad Request",
        401: "Unauthorized", 403: "Forbidden", 404: "Not Found",
        429: "Too Many Requests", 500: "Server Err",
    }
    return phrases.get(code, "")


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Return the pct-th percentile of a sorted list (linear interpolation)."""
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * pct / 100.0
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)


async def one_request(session: aiohttp.ClientSession, url: str,
                      timeout: float) -> RequestResult:
    """Perform a single GET request and measure its latency."""
    start = time.perf_counter()
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            await resp.read()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RequestResult(status=resp.status, elapsed_ms=elapsed_ms)
    except asyncio.TimeoutError:
        return RequestResult(error="timeout")
    except aiohttp.ClientError:
        return RequestResult(error="connection")


async def generate_requests(url: str, rps: int, duration: int,
                            wait_timeout: float,
                            report: TestReport) -> None:
    """Issue rps requests per second for duration seconds, then wait."""
    connector = aiohttp.TCPConnector(limit=0)
    timeout_total = wait_timeout
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks: list[asyncio.Task] = []
        interval = 1.0 / rps
        start_time = time.monotonic()
        for i in range(rps * duration):
            # Schedule each request at its target start time.
            target = start_time + i * interval
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(one_request(session, url, timeout_total)))
        # Wait for all in-flight requests, but no longer than wait_timeout.
        done, pending = await asyncio.wait(tasks, timeout=wait_timeout)
        for task in pending:
            task.cancel()
        for task in done:
            try:
                report.add(task.result())
            except asyncio.CancelledError:
                pass


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Async HTTP load tester")
    parser.add_argument("--url", required=True, help="Target URL")
    parser.add_argument("--rps", type=int, default=10, help="Requests per second")
    parser.add_argument("--duration", type=int, default=5, help="Test duration, seconds")
    parser.add_argument("--wait-timeout", type=float, default=5.0,
                        help="Extra seconds to wait for responses")
    return parser.parse_args()


async def main() -> None:
    """Entry point."""
    args = parse_args()
    report = TestReport(url=args.url, rps=args.rps,
                        duration=args.duration, wait_timeout=args.wait_timeout)
    await generate_requests(args.url, args.rps, args.duration,
                            args.wait_timeout, report)
    print(report.render())


if __name__ == "__main__":
    asyncio.run(main())

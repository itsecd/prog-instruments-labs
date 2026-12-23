"""Асинхронный нагрузочный тестер сайтов на aiohttp."""

import argparse
import asyncio
import http
import math
import statistics
import time
from collections import Counter

import aiohttp


async def fetch(
    session: aiohttp.ClientSession, url: str
) -> tuple[int | None, float | None, str | None]:
    started = time.perf_counter()
    try:
        async with session.get(url) as response:
            await response.read()
            elapsed_ms = (time.perf_counter() - started) * 1000
            return response.status, elapsed_ms, None
    except asyncio.CancelledError:
        raise
    except (aiohttp.ClientError, OSError):
        return None, None, "connection"
    except Exception:
        return None, None, "other"


async def run_load(
    url: str,
    rps: float,
    duration: float,
    wait_timeout: float,
    concurrency: int,
) -> tuple[list[tuple[int | None, float | None, str | None]], int]:
    total = max(1, round(rps * duration))
    interval = 1 / rps
    timeout = aiohttp.ClientTimeout(total=None)
    connector = aiohttp.TCPConnector(limit=concurrency)

    async with aiohttp.ClientSession(
        connector=connector, timeout=timeout
    ) as session:
        tasks: list[asyncio.Task] = []
        loop = asyncio.get_running_loop()
        start = loop.time()

        for index in range(total):
            target = start + index * interval
            delay = target - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(fetch(session, url)))

        remaining_test = max(0.0, start + duration - loop.time())
        done, pending = await asyncio.wait(
            tasks, timeout=remaining_test + wait_timeout
        )
        timed_out = len(pending)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        results = [task.result() for task in done]

    return results, timed_out


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percent / 100 * len(ordered)) - 1)
    return ordered[index]


def build_report(
    url: str,
    rps: float,
    duration: float,
    wait_timeout: float,
    total: int,
    results: list[tuple[int | None, float | None, str | None]],
    timed_out: int,
) -> str:
    statuses: Counter[int] = Counter()
    latencies: list[float] = []
    connection_errors = 0
    other_errors = 0

    for status, elapsed_ms, error in results:
        if status is not None:
            statuses[status] += 1
            if status < 400 and elapsed_ms is not None:
                latencies.append(elapsed_ms)
        elif error == "connection":
            connection_errors += 1
        else:
            other_errors += 1

    success = sum(count for status, count in statuses.items() if status < 400)
    http_errors = sum(count for status, count in statuses.items() if status >= 400)
    failed = timed_out + connection_errors + other_errors + http_errors

    lines = [
        f"Target URL: {url}",
        f"Test duration: {duration:g}s, RPS: {rps:g} (total {total} requests)",
        f"Timeout for responses: {wait_timeout:g}s",
        "",
        "=== Request Summary ===",
        f"Total requests sent:    {total}",
        f"Completed successfully: {success}",
        f"Failed requests:        {failed}",
        f"- Timeout errors:       {timed_out}",
        f"- Connection errors:    {connection_errors}",
        f"- HTTP errors:          {http_errors}",
    ]
    if other_errors:
        lines.append(f"- Other errors:         {other_errors}")

    lines.append("")
    lines.append("=== Response Time (ms), successful responses ===")
    if latencies:
        lines.extend(
            [
                f"Min:     {min(latencies):.0f}",
                f"Max:     {max(latencies):.0f}",
                f"Mean:    {statistics.fmean(latencies):.1f}",
                f"Median:  {percentile(latencies, 50):.0f}",
                f"p75:     {percentile(latencies, 75):.0f}",
                f"p90:     {percentile(latencies, 90):.0f}",
                f"p95:     {percentile(latencies, 95):.0f}",
                f"p99:     {percentile(latencies, 99):.0f}",
            ]
        )
    else:
        lines.append("No successful responses")

    lines.append("")
    lines.append("=== Status Code Distribution ===")
    if statuses:
        for status in sorted(statuses):
            try:
                phrase = http.HTTPStatus(status).phrase
            except ValueError:
                phrase = "Unknown"
            lines.append(f"{status} {phrase}: {statuses[status]}")
    if timed_out:
        lines.append(f"Timeouts: {timed_out}")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Асинхронный нагрузочный тестер HTTP/HTTPS"
    )
    parser.add_argument("url")
    parser.add_argument("--rps", type=float, default=10)
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--wait-timeout", type=float, default=5)
    parser.add_argument("--concurrency", type=int, default=1000)
    args = parser.parse_args(argv)

    if args.rps <= 0:
        parser.error("RPS должен быть положительным")
    if args.duration <= 0:
        parser.error("Длительность должна быть положительной")
    if args.wait_timeout < 0:
        parser.error("Таймаут ожидания не может быть отрицательным")
    if args.concurrency <= 0:
        parser.error("Лимит соединений должен быть положительным")
    return args


async def main() -> None:
    args = parse_args()
    total = max(1, round(args.rps * args.duration))
    results, timed_out = await run_load(
        args.url,
        args.rps,
        args.duration,
        args.wait_timeout,
        args.concurrency,
    )
    print(
        build_report(
            args.url,
            args.rps,
            args.duration,
            args.wait_timeout,
            total,
            results,
            timed_out,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())

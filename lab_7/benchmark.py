"""Reproducible local before/after benchmark for the Lab 8 async downloader."""

from __future__ import annotations

import asyncio
import cProfile
import hashlib
import io
import pstats
import tempfile
import time
import tracemalloc
from pathlib import Path

from aiohttp import web

from downloader import DownloadOne, download_all, download_one, download_one_buffered

PAYLOAD_BYTES = 8 * 1024 * 1024
SERVER_CHUNK = b"x" * (64 * 1024)
URL_COUNT = 6
CONCURRENCY = 4


async def payload_handler(request: web.Request) -> web.StreamResponse:
    """Serve a fixed-size response in chunks without external network access."""
    response = web.StreamResponse(
        status=200,
        headers={"Content-Type": "application/octet-stream"},
    )
    await response.prepare(request)
    for _ in range(PAYLOAD_BYTES // len(SERVER_CHUNK)):
        await response.write(SERVER_CHUNK)
    await response.write_eof()
    return response


async def run_workload(download_one_fn: DownloadOne) -> tuple[tuple[int, str], ...]:
    """Download six identical 8 MiB responses and return size/hash checks."""
    app = web.Application()
    app.router.add_get("/payload/{number}", payload_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    port = site._server.sockets[0].getsockname()[1]

    try:
        urls = [f"http://127.0.0.1:{port}/payload/{number}" for number in range(URL_COUNT)]
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory)
            paths = await download_all(
                urls,
                destination,
                limit=CONCURRENCY,
                download_one_fn=download_one_fn,
            )
            results: list[tuple[int, str]] = []
            for path in paths:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                results.append((path.stat().st_size, digest))
            return tuple(results)
    finally:
        await runner.cleanup()


def measure(label: str, download_one_fn: DownloadOne) -> tuple[str, tuple[tuple[int, str], ...], float, float]:
    """Measure wall time, peak traced memory, and cProfile hotspots."""
    tracemalloc.start()
    started = time.perf_counter()
    result = asyncio.run(run_workload(download_one_fn))
    wall_seconds = time.perf_counter() - started
    _current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    profiler = cProfile.Profile()
    profiled_result = profiler.runcall(asyncio.run, run_workload(download_one_fn))
    if profiled_result != result:
        raise AssertionError("profiled output differs from measured output")

    profile_text = io.StringIO()
    pstats.Stats(profiler, stream=profile_text).sort_stats("cumulative").print_stats(20)
    total_bytes = sum(size for size, _digest in result)
    unique_hashes = sorted({digest for _size, digest in result})
    report = "\n".join(
        [
            f"=== Async downloader {label} ===",
            f"Input: {URL_COUNT} local HTTP responses, {PAYLOAD_BYTES // (1024 * 1024)} MiB each",
            f"Concurrency limit: {CONCURRENCY}",
            f"Output: {len(result)} files, {total_bytes // (1024 * 1024)} MiB total",
            f"SHA-256 values: {', '.join(unique_hashes)}",
            f"Wall time (tracemalloc run): {wall_seconds:.4f} s",
            f"Peak traced memory: {peak_bytes / (1024 * 1024):.2f} MiB",
            "",
            "--- cProfile, sorted by cumulative time ---",
            profile_text.getvalue(),
        ]
    )
    return report, result, wall_seconds, peak_bytes / (1024 * 1024)


def main() -> None:
    cases: tuple[tuple[str, DownloadOne], ...] = (
        ("before", download_one_buffered),
        ("after", download_one),
    )
    results: dict[str, tuple[tuple[int, str], ...]] = {}
    metrics: dict[str, tuple[float, float]] = {}

    for label, download_one_fn in cases:
        report, result, wall_seconds, peak_mib = measure(label, download_one_fn)
        results[label] = result
        metrics[label] = (wall_seconds, peak_mib)
        output = Path(f"profiles/{label}_profile.txt")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
        print(report)
        print(f"Saved {output}")

    if results["before"] != results["after"]:
        raise AssertionError("before and after downloads produced different files")

    before_wall, before_peak = metrics["before"]
    after_wall, after_peak = metrics["after"]
    print(
        "\nSummary: "
        f"wall {before_wall:.4f}s -> {after_wall:.4f}s; "
        f"peak traced memory {before_peak:.2f} MiB -> {after_peak:.2f} MiB; "
        "downloaded files are byte-identical."
    )


if __name__ == "__main__":
    main()

"""Синтетический, но повторяемый профиль парсинга HTML каталога."""

from __future__ import annotations

import cProfile
import io
import json
import pstats
import statistics
import time
import tracemalloc
from collections.abc import Callable

from url_extractor import extract_mp3_urls


def make_catalog_html(size: int = 20_000) -> str:
    blocks = ["<html><body>"]
    for index in range(size):
        url = f"https://assets.mixkit.co/music/track-{index % 500}.mp3"
        blocks.append(f'<a href="{url}">track</a><audio src="{url}"></audio>')
    blocks.append("</body></html>")
    return "".join(blocks)


def profile(function: Callable[[str], list[str]], html: str) -> dict[str, object]:
    function(html)  # прогрев интерпретатора и аллокатора
    samples: list[float] = []
    for _ in range(5):
        started = time.perf_counter()
        result = function(html)
        samples.append(time.perf_counter() - started)

    tracemalloc.start()
    function(html)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    profiler = cProfile.Profile()
    profiler.enable()
    function(html)
    profiler.disable()
    stats_stream = io.StringIO()
    (
        pstats.Stats(profiler, stream=stats_stream)
        .strip_dirs()
        .sort_stats("cumtime")
        .print_stats(8)
    )
    return {
        "median_seconds": statistics.median(samples),
        "peak_bytes": peak,
        "unique_urls": len(result),
        "profile": stats_stream.getvalue(),
    }


if __name__ == "__main__":
    page = make_catalog_html()
    print(json.dumps(profile(extract_mp3_urls, page), indent=2))

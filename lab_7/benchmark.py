"""Benchmark and profiler script for TextConverter (Lab 7).

Generates a deterministic temporary file with 100,000 lines and 100 PAGE_BREAK
markers, measures wall-clock time, peak RAM (tracemalloc), and cProfile/pstats
hotspots for both UnicodeFileToHtmlTextConverter and HtmlPagesConverter.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import tempfile
import time
import tracemalloc
from pathlib import Path

from html_pages import HtmlPagesConverter
from text_converter import UnicodeFileToHtmlTextConverter

TOTAL_LINES = 100_000
PAGES = 100
LINES_PER_PAGE = TOTAL_LINES // PAGES


def generate_dataset(path: Path) -> None:
    """Create a deterministic text file containing HTML special characters."""
    chunk: list[str] = []
    for page in range(PAGES):
        for i in range(LINES_PER_PAGE):
            chunk.append(
                f"Page {page:03d} line {i:04d}: <item id=\"{i}\"> "
                f"alpha & beta 'gamma'   \n"
            )
        if page < PAGES - 1:
            chunk.append("PAGE_BREAK\n")
    path.write_text("".join(chunk), encoding="utf-8")


def run_workload(dataset_path: str) -> tuple[int, int]:
    """Run both converters and return output lengths as sanity checksums."""
    full_html = UnicodeFileToHtmlTextConverter(dataset_path).convert_to_html()

    pages_converter = HtmlPagesConverter(dataset_path)
    total_page_chars = 0
    for page_index in range(PAGES):
        total_page_chars += len(pages_converter.get_html_page(page_index))

    return len(full_html), total_page_chars


def measure(dataset_path: str, label: str) -> str:
    """Collect wall-clock time, tracemalloc peak memory, and cProfile report."""
    # Wall time + peak memory run
    tracemalloc.start()
    t0 = time.perf_counter()
    full_len, pages_len = run_workload(dataset_path)
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # cProfile run
    profiler = cProfile.Profile()
    profiler.enable()
    run_workload(dataset_path)
    profiler.disable()

    tottime_stream = io.StringIO()
    pstats.Stats(profiler, stream=tottime_stream).sort_stats("tottime").print_stats(15)

    cumtime_stream = io.StringIO()
    pstats.Stats(profiler, stream=cumtime_stream).sort_stats("cumtime").print_stats(15)

    lines = [
        f"=== TextConverter Benchmark ({label}) ===",
        f"Dataset: {TOTAL_LINES} lines, {PAGES} pages",
        f"Checksum (full_html_len, pages_len): ({full_len}, {pages_len})",
        f"Wall time: {elapsed:.4f} s",
        f"Peak traced memory: {peak_bytes / (1024 * 1024):.2f} MiB",
        "",
        "--- cProfile Top 15 by tottime ---",
        tottime_stream.getvalue(),
        "--- cProfile Top 15 by cumtime ---",
        cumtime_stream.getvalue(),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile TextConverter workload.")
    parser.add_argument("--label", default="baseline", help="Label for this run.")
    parser.add_argument(
        "--save-profile",
        type=Path,
        default=None,
        help="Optional path to save the profiling report.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp_dir:
        dataset = Path(tmp_dir) / "large_book.txt"
        generate_dataset(dataset)
        report = measure(str(dataset), args.label)

    print(report)
    if args.save_profile is not None:
        args.save_profile.parent.mkdir(parents=True, exist_ok=True)
        args.save_profile.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Aggregate the CUDA experiment results and draw comparison plots."""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    BLOCK_SIZES,
    DEFAULT_SPEEDUP_MARKER,
    FIGURE_SIZE,
    FONT_SIZE,
    GRID_ALPHA,
    KERNEL_BASIC,
    KERNEL_PLOT_NAMES,
    KERNEL_SHARED,
    KERNEL_TYPES,
    LINE_WIDTH,
    MARKER_SIZE,
    MEDIUM_LINE,
    PALETTE_POINTS,
    PLOT_DPI,
    PLOTS_DIR,
    RESULTS_FILE,
    SPEEDUP_MARKERS,
    SPEEDUP_PLOT_FILE,
    TIME_PLOT_FILE,
    WIDE_LINE,
)
from logging_config import get_logger, log_event, setup_logging

logger = get_logger("analyze_results")


def setup_style() -> None:
    """Apply the plot style used by all figures."""
    plt.style.use("ggplot")
    plt.rcParams["font.size"] = FONT_SIZE
    plt.rcParams["figure.figsize"] = FIGURE_SIZE


def ensure_plots_dir() -> None:
    """Create the directory for plots if it does not exist."""
    if not PLOTS_DIR.exists():
        log_event(logger, logging.DEBUG, "PLOTS_DIR_CREATED", path=str(PLOTS_DIR))
    PLOTS_DIR.mkdir(exist_ok=True)


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Average the execution time over repeated runs."""
    keys = ["N", "block_size", "kernel_type"]
    return df.groupby(keys)["time_seconds"].mean().reset_index()


def load_and_aggregate(path: str = RESULTS_FILE) -> pd.DataFrame:
    """Read the experiment results and average them over runs."""
    try:
        raw = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        log_event(
            logger,
            logging.ERROR,
            "RESULTS_READ_FAILED",
            path=str(path),
            error=f"{type(error).__name__}: {error}",
        )
        raise
    result = aggregate_results(raw)
    log_event(
        logger,
        logging.INFO,
        "RESULTS_LOADED",
        path=str(path),
        rows=len(raw),
        configurations=len(result),
    )
    return result


def select_times(df: pd.DataFrame, block_size: int, kernel_type: int) -> pd.DataFrame:
    """Rows of one block size and kernel type, sorted by matrix size."""
    mask = (df["block_size"] == block_size) & (df["kernel_type"] == kernel_type)
    return df[mask].sort_values("N")


def compute_speedups(
    df: pd.DataFrame, block_size: int, kernel_type: int = KERNEL_SHARED
) -> tuple[list[int], list[float]]:
    """Speedup of a kernel relative to the basic kernel with the first block size."""
    base = select_times(df, BLOCK_SIZES[0], KERNEL_BASIC).set_index("N")["time_seconds"]
    data = select_times(df, block_size, kernel_type).set_index("N")["time_seconds"]
    all_sizes = sorted(df["N"].unique())
    sizes = [n for n in all_sizes if n in data.index]
    if len(sizes) < len(all_sizes):
        log_event(
            logger,
            logging.WARNING,
            "SPEEDUP_SIZES_MISSING",
            block_size=block_size,
            missing=[int(n) for n in all_sizes if n not in data.index],
        )
    return sizes, [base[n] / data[n] for n in sizes]


def finish_plot(filename: str, xlabel: str, ylabel: str, title: str) -> None:
    """Add labels to the current figure, save it and close it."""
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=GRID_ALPHA)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=PLOT_DPI)
    plt.close()
    log_event(logger, logging.INFO, "PLOT_SAVED", path=str(PLOTS_DIR / filename))


def plot_comparison(df: pd.DataFrame) -> None:
    """Plot execution time against matrix size for every kernel and block size."""
    log_event(logger, logging.DEBUG, "PLOT_STARTED", plot="time_comparison")
    plt.figure()

    palette = plt.cm.viridis(np.linspace(0, 1, PALETTE_POINTS))
    for block_size, color in zip(BLOCK_SIZES, palette, strict=False):
        for kernel_type in KERNEL_TYPES:
            data = select_times(df, block_size, kernel_type)
            label = f"{KERNEL_PLOT_NAMES[kernel_type]}, block {block_size}x{block_size}"
            marker = "o" if kernel_type == KERNEL_BASIC else "s"
            plt.plot(
                data["N"],
                data["time_seconds"],
                marker=marker,
                color=color,
                linewidth=LINE_WIDTH,
                markersize=MARKER_SIZE,
                label=label,
            )

    plt.xscale("log")
    plt.yscale("log")
    finish_plot(
        TIME_PLOT_FILE,
        "Matrix size (N)",
        "Execution time (seconds)",
        "CUDA: Execution time vs Matrix size",
    )


def plot_speedup_vs_basic(df: pd.DataFrame) -> None:
    """Plot the speedup of the shared memory kernel over the basic kernel."""
    log_event(logger, logging.DEBUG, "PLOT_STARTED", plot="speedup")
    plt.figure()

    for block_size in BLOCK_SIZES:
        sizes, speedups = compute_speedups(df, block_size)
        plt.plot(
            sizes,
            speedups,
            marker=SPEEDUP_MARKERS.get(block_size, DEFAULT_SPEEDUP_MARKER),
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            label=f"Shared memory, block {block_size}x{block_size}",
        )

    plt.axhline(
        y=1, color="k", linestyle="--", alpha=0.5, label="Basic kernel baseline"
    )
    finish_plot(
        SPEEDUP_PLOT_FILE,
        "Matrix size (N)",
        f"Speedup vs Basic {BLOCK_SIZES[0]}x{BLOCK_SIZES[0]}",
        "CUDA: Speedup comparison",
    )


def print_summary_table(df: pd.DataFrame) -> None:
    """Print execution times of all configurations as a table."""
    print("\n" + "=" * WIDE_LINE)
    print("SUMMARY TABLE (CUDA)")
    print("=" * WIDE_LINE)

    pivot = df.pivot_table(
        index="N", columns=["block_size", "kernel_type"], values="time_seconds"
    )
    print("\nExecution time (seconds):")
    print("-" * MEDIUM_LINE)
    print(pivot.round(6))
    print("=" * WIDE_LINE)


def main() -> None:
    """Load the results, print the summary and save the plots."""
    log_event(logger, logging.INFO, "APP_STARTED", script="analyze_results")

    setup_style()
    ensure_plots_dir()
    df = load_and_aggregate()
    print_summary_table(df)

    plot_comparison(df)
    plot_speedup_vs_basic(df)

    log_event(logger, logging.INFO, "ANALYSIS_FINISHED", plots_dir=str(PLOTS_DIR))


if __name__ == "__main__":
    setup_logging()
    main()

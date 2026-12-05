"""Unit tests for analyze_results."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import analyze_results as ar
from config import RESULTS_FILE, SPEEDUP_PLOT_FILE, TIME_PLOT_FILE


def make_raw() -> pd.DataFrame:
    """Two runs for sizes 100 and 200, block 16 and 32, both kernels."""
    rows = []
    for size in (100, 200):
        for block in (16, 32):
            for kernel in (0, 1):
                base = size / 100 * (2.0 if kernel == 0 else 1.0)
                rows.append([size, block, kernel, 1, base])
                rows.append([size, block, kernel, 2, base + 0.2])
    return pd.DataFrame(
        rows, columns=["N", "block_size", "kernel_type", "run", "time_seconds"]
    )


@pytest.fixture
def aggregated() -> pd.DataFrame:
    return ar.aggregate_results(make_raw())


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_aggregate_results_averages_runs(aggregated: pd.DataFrame) -> None:
    assert len(aggregated) == 8
    row = aggregated[
        (aggregated["N"] == 100)
        & (aggregated["block_size"] == 16)
        & (aggregated["kernel_type"] == 0)
    ]
    assert row["time_seconds"].iloc[0] == pytest.approx(2.1)
    assert "run" not in aggregated.columns


def test_select_times_filters_and_sorts() -> None:
    shuffled = ar.aggregate_results(make_raw()).sample(frac=1, random_state=3)
    selected = ar.select_times(shuffled, 32, 1)
    assert list(selected["N"]) == [100, 200]
    assert set(selected["block_size"]) == {32}
    assert set(selected["kernel_type"]) == {1}


def test_select_times_returns_empty_for_unknown_block(aggregated: pd.DataFrame) -> None:
    assert ar.select_times(aggregated, 64, 0).empty


@pytest.mark.parametrize("block_size", [16, 32])
def test_compute_speedups_against_basic_kernel(
    aggregated: pd.DataFrame, block_size: int
) -> None:
    sizes, speedups = ar.compute_speedups(aggregated, block_size)
    assert sizes == [100, 200]
    # basic: 2.1 and 4.1, shared: 1.1 and 2.1
    assert speedups == pytest.approx([2.1 / 1.1, 4.1 / 2.1])


def test_compute_speedups_of_basic_kernel_is_one(aggregated: pd.DataFrame) -> None:
    _, speedups = ar.compute_speedups(aggregated, 16, kernel_type=0)
    assert speedups == pytest.approx([1.0, 1.0])


def test_compute_speedups_reports_missing_sizes(
    aggregated: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    incomplete = aggregated[
        ~(
            (aggregated["N"] == 200)
            & (aggregated["block_size"] == 32)
            & (aggregated["kernel_type"] == 1)
        )
    ]
    with caplog.at_level(logging.WARNING):
        sizes, speedups = ar.compute_speedups(incomplete, 32)
    assert sizes == [100]
    assert len(speedups) == 1
    assert any("SPEEDUP_SIZES_MISSING" in r.getMessage() for r in caplog.records)


def test_load_and_aggregate_reads_csv(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    make_raw().to_csv(path, index=False)
    result = ar.load_and_aggregate(str(path))
    assert len(result) == 8


def test_load_and_aggregate_missing_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(FileNotFoundError):
        ar.load_and_aggregate(str(tmp_path / "none.csv"))
    assert any("RESULTS_READ_FAILED" in r.getMessage() for r in caplog.records)


def test_load_and_aggregate_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(pd.errors.EmptyDataError):
        ar.load_and_aggregate(str(path))


def test_ensure_plots_dir_creates_directory_once(workdir: Path) -> None:
    ar.ensure_plots_dir()
    ar.ensure_plots_dir()
    assert (workdir / "plots").is_dir()


def test_setup_style_changes_font_size() -> None:
    ar.setup_style()
    assert plt.rcParams["font.size"] == ar.FONT_SIZE


def test_print_summary_table_contains_every_size(
    aggregated: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    ar.print_summary_table(aggregated)
    out = capsys.readouterr().out
    assert "SUMMARY TABLE (CUDA)" in out
    assert "100" in out
    assert "200" in out
    assert "2.1" in out


def test_finish_plot_saves_and_closes_figure(workdir: Path) -> None:
    ar.ensure_plots_dir()
    plt.figure()
    plt.plot([1, 2], [1, 2], label="line")
    ar.finish_plot("one.png", "x", "y", "title")
    assert (workdir / "plots" / "one.png").stat().st_size > 0
    assert plt.get_fignums() == []


@pytest.mark.parametrize(
    ("plot", "filename"),
    [
        (ar.plot_comparison, TIME_PLOT_FILE),
        (ar.plot_speedup_vs_basic, SPEEDUP_PLOT_FILE),
    ],
)
def test_plot_functions_create_png(
    workdir: Path, aggregated: pd.DataFrame, plot, filename: str
) -> None:
    ar.ensure_plots_dir()
    plot(aggregated)
    assert (workdir / "plots" / filename).stat().st_size > 0


def test_main_runs_full_analysis(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_raw().to_csv(workdir / RESULTS_FILE, index=False)
    ar.main()
    assert (workdir / "plots" / TIME_PLOT_FILE).exists()
    assert (workdir / "plots" / SPEEDUP_PLOT_FILE).exists()
    assert "SUMMARY TABLE" in capsys.readouterr().out

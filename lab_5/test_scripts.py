"""Tests for the refactored experiment scripts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analyze_results
import generate_matrix
import matrix_io
import run_experiments
import verify
from config import KERNEL_BASIC, KERNEL_SHARED


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Execution time: 0.125 sec\n", 0.125),
        ("log line\nExecution time: 3 seconds\nother", 3.0),
        ("no timing here", None),
        ("", None),
    ],
)
def test_parse_execution_time(output: str, expected: float | None) -> None:
    assert run_experiments.parse_execution_time(output) == expected


def make_results() -> pd.DataFrame:
    rows = []
    for n in (200, 400):
        for block in (16, 32):
            for kernel in (KERNEL_BASIC, KERNEL_SHARED):
                base = n / 100 * (1 if kernel == KERNEL_BASIC else 0.5)
                for run in (1, 2):
                    rows.append([n, block, kernel, run, base * (run + 1) / 1.5])
    columns = ["N", "block_size", "kernel_type", "run", "time_seconds"]
    return pd.DataFrame(rows, columns=columns)


def test_aggregate_results_averages_runs() -> None:
    result = analyze_results.aggregate_results(make_results())
    assert len(result) == 8
    row = result[
        (result["N"] == 200)
        & (result["block_size"] == 16)
        & (result["kernel_type"] == KERNEL_BASIC)
    ]
    assert row["time_seconds"].iloc[0] == pytest.approx(2.0 * 2.5 / 1.5)


def test_compute_speedups() -> None:
    df = analyze_results.aggregate_results(make_results())
    sizes, speedups = analyze_results.compute_speedups(df, 16)
    assert sizes == [200, 400]
    assert speedups == pytest.approx([2.0, 2.0])


def test_compute_speedups_skips_missing_sizes() -> None:
    df = analyze_results.aggregate_results(make_results())
    df = df[~((df["N"] == 200) & (df["block_size"] == 32) & (df["kernel_type"] == 1))]
    sizes, speedups = analyze_results.compute_speedups(df, 32)
    assert sizes == [400]
    assert len(speedups) == 1


def test_matrix_io_roundtrip(tmp_path: Path) -> None:
    matrix = np.arange(9, dtype=np.float32).reshape(3, 3)
    path = tmp_path / "m.txt"
    matrix_io.write_matrix(path, matrix)
    assert path.read_text().splitlines()[0] == "3"
    assert np.allclose(matrix_io.read_matrix(path), matrix)


def test_generate_matrices_writes_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert generate_matrix.main(["generate_matrix.py", "4"]) == 0
    for name in ("matrixA.txt", "matrixB.txt"):
        assert matrix_io.read_matrix(tmp_path / name).shape == (4, 4)


def test_generate_matrix_requires_size() -> None:
    assert generate_matrix.main(["generate_matrix.py"]) == 1


def test_verify_detects_correct_and_wrong_result() -> None:
    a = np.eye(3) * 2
    b = np.arange(9.0).reshape(3, 3)
    assert verify.is_correct(a, b, a @ b)
    assert not verify.is_correct(a, b, a @ b + 1)


def test_verify_main(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = np.eye(2)
    b = np.array([[1.0, 2.0], [3.0, 4.0]])
    paths = [tmp_path / name for name in ("a.txt", "b.txt", "c.txt")]
    for path, matrix in zip(paths, (a, b, a @ b), strict=True):
        matrix_io.write_matrix(path, matrix)
    assert verify.main(["verify.py", *map(str, paths)]) == 0
    assert "passed" in capsys.readouterr().out

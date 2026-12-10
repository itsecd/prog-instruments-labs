"""Unit tests for run_experiments: the external programs are replaced by mocks."""

import csv
import logging
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

import run_experiments
from config import (
    CSV_HEADER,
    GENERATOR_SCRIPT,
    MATRIX_A_FILE,
    MATRIX_B_FILE,
    PROGRAM_PATH,
    RESULT_FILE,
)

REAL_GENERATE_MATRICES = run_experiments.generate_matrices


def completed(stdout: str = "", returncode: int = 0, stderr: str = "") -> mock.Mock:
    return mock.Mock(stdout=stdout, returncode=returncode, stderr=stderr)


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Execution time: 0.123 seconds", 0.123),
        ("Execution time: 2", 2.0),
        ("Execution time: 0.0 s", 0.0),
        ("start\nExecution time: 1.5 ms\nend", 1.5),
        ("Result written\nDone", None),
        ("", None),
        ("Execution time:", None),
        ("Execution time: fast", None),
    ],
)
def test_parse_execution_time(output: str, expected: float | None) -> None:
    assert run_experiments.parse_execution_time(output) == expected


def test_parse_execution_time_logs_unreadable_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        run_experiments.parse_execution_time("Execution time: fast")
    assert any("TIME_PARSE_FAILED" in r.getMessage() for r in caplog.records)


def test_generate_matrices_runs_generator_with_size() -> None:
    with mock.patch("subprocess.run", return_value=completed()) as run:
        run_experiments.generate_matrices(400)
    assert run.call_args.args[0] == [sys.executable, GENERATOR_SCRIPT, "400"]


def test_generate_matrices_survives_generator_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    failed = completed(returncode=2, stderr="boom")
    with (
        mock.patch("subprocess.run", return_value=failed),
        caplog.at_level(logging.WARNING),
    ):
        run_experiments.generate_matrices(200)
    assert any("GENERATOR_FAILED" in r.getMessage() for r in caplog.records)


def test_run_program_builds_command_and_returns_stdout() -> None:
    with mock.patch("subprocess.run", return_value=completed("out")) as run:
        assert run_experiments.run_program(32, 1) == "out"
    assert run.call_args.args[0] == [
        PROGRAM_PATH,
        MATRIX_A_FILE,
        MATRIX_B_FILE,
        RESULT_FILE,
        "32",
        "1",
    ]


def test_run_program_returns_output_of_failed_program(
    caplog: pytest.LogCaptureFixture,
) -> None:
    failed = completed("partial", returncode=1, stderr="cuda error")
    with (
        mock.patch("subprocess.run", return_value=failed),
        caplog.at_level(logging.WARNING),
    ):
        assert run_experiments.run_program(16, 0) == "partial"
    assert any("PROGRAM_FAILED" in r.getMessage() for r in caplog.records)


def test_run_program_reraises_when_program_is_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        mock.patch("subprocess.run", side_effect=FileNotFoundError),
        caplog.at_level(logging.ERROR),
        pytest.raises(FileNotFoundError),
    ):
        run_experiments.run_program(16, 0)
    assert any("PROGRAM_NOT_FOUND" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [("Execution time: 0.25 s", 0.25), ("no timing here", None)],
)
def test_run_experiment_uses_stubbed_program(
    stdout: str, expected: float | None
) -> None:
    with (
        mock.patch.object(run_experiments, "generate_matrices") as generate,
        mock.patch.object(run_experiments, "run_program", return_value=stdout) as run,
    ):
        assert run_experiments.run_experiment(800, 16, 1) == expected
    generate.assert_not_called()
    run.assert_called_once_with(16, 1)


def test_run_experiment_logs_missing_time_as_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        mock.patch.object(run_experiments, "run_program", return_value=""),
        caplog.at_level(logging.ERROR),
    ):
        run_experiments.run_experiment(200, 16, 0)
    assert any("EXECUTION_TIME_MISSING" in r.getMessage() for r in caplog.records)


@pytest.fixture
def small_series(monkeypatch: pytest.MonkeyPatch, workdir: Path) -> Path:
    """A series of 2 sizes x 1 block x 2 kernels x 2 runs without waiting."""
    monkeypatch.setattr(run_experiments, "MATRIX_SIZES", [10, 20])
    monkeypatch.setattr(run_experiments, "BLOCK_SIZES", [16])
    monkeypatch.setattr(run_experiments, "NUM_RUNS", 2)
    monkeypatch.setattr(run_experiments.time, "sleep", mock.Mock())
    monkeypatch.setattr(run_experiments, "generate_matrices", mock.Mock())
    return workdir


def read_rows(directory: Path) -> list[list[str]]:
    with open(directory / run_experiments.RESULTS_FILE, newline="") as file:
        return list(csv.reader(file))


def test_main_writes_header_and_one_row_per_run(small_series: Path) -> None:
    timings = mock.Mock(return_value=0.5)
    with mock.patch.object(run_experiments, "run_experiment", timings):
        run_experiments.main()

    rows = read_rows(small_series)
    assert rows[0] == CSV_HEADER
    assert len(rows) == 1 + 2 * 1 * 2 * 2
    assert rows[1] == ["10", "16", "0", "1", "0.5"]
    assert rows[-1] == ["20", "16", "1", "2", "0.5"]
    assert timings.call_count == 8


def test_main_skips_failed_experiments(
    small_series: Path, caplog: pytest.LogCaptureFixture
) -> None:
    results = [0.1, None, 0.3, 0.4, None, None, 0.7, 0.8]
    with (
        mock.patch.object(run_experiments, "run_experiment", side_effect=results),
        caplog.at_level(logging.INFO),
    ):
        run_experiments.main()

    assert len(read_rows(small_series)) == 1 + 5
    saved = [r for r in caplog.records if "RESULTS_SAVED" in r.getMessage()]
    assert saved[0].levelno == logging.WARNING
    assert '"failed": 3' in saved[0].getMessage()


def test_main_generates_matrices_once_per_size(small_series: Path) -> None:
    with mock.patch.object(run_experiments, "run_experiment", return_value=1.0):
        run_experiments.main()
    assert run_experiments.generate_matrices.call_args_list == [
        mock.call(10),
        mock.call(20),
    ]


def test_main_generates_matrices_before_the_first_run_of_a_size(
    small_series: Path,
) -> None:
    events: list[str] = []
    run_experiments.generate_matrices.side_effect = lambda size: events.append(
        f"generate {size}"
    )

    def fake_experiment(size: int, block_size: int, kernel_type: int) -> float:
        events.append(f"run {size}")
        return 1.0

    with mock.patch.object(run_experiments, "run_experiment", fake_experiment):
        run_experiments.main()

    assert events == ["generate 10"] + ["run 10"] * 4 + ["generate 20"] + ["run 20"] * 4


def test_main_pauses_after_every_run(small_series: Path) -> None:
    with mock.patch.object(run_experiments, "run_experiment", return_value=1.0):
        run_experiments.main()
    assert run_experiments.time.sleep.call_count == 8


def test_main_with_missing_program_stops_with_error(small_series: Path) -> None:
    with (
        mock.patch("subprocess.run", side_effect=FileNotFoundError),
        pytest.raises(FileNotFoundError),
    ):
        run_experiments.main()


def test_generator_runs_once_per_size_and_program_once_per_run(
    small_series: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_experiments, "generate_matrices", REAL_GENERATE_MATRICES)
    responses = []
    for _ in range(2):
        responses.append(completed())
        responses.extend([completed("Execution time: 0.1 s")] * 4)
    with mock.patch.object(subprocess, "run", side_effect=responses) as run:
        run_experiments.main()
    assert run.call_count == 2 * (1 + 4)
    assert len(read_rows(small_series)) == 1 + 8

"""Tests for the logging of the experiment scripts."""

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analyze_results
import generate_matrix
import logging_config
import matrix_io
import run_experiments
import verify
from config import APP_NAME

LOGGER_NAME = APP_NAME


def messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def has_event(caplog: pytest.LogCaptureFixture, level: int, event: str) -> bool:
    return any(
        record.levelno == level and record.getMessage().startswith(event + "\t")
        for record in caplog.records
    )


@pytest.fixture
def clean_logger():
    yield
    logger = logging.getLogger(APP_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def test_log_event_writes_code_and_json(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging_config.get_logger("test")
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        logging_config.log_event(logger, logging.INFO, "SOME_EVENT", b=2, a="текст")
    assert messages(caplog) == ['SOME_EVENT\t{"a": "текст", "b": 2}']


def test_setup_logging_writes_formatted_file(tmp_path: Path, clean_logger) -> None:
    log_file = tmp_path / "logs" / "app.log"
    logger = logging_config.setup_logging(log_file=log_file)
    logging_config.log_event(
        logging_config.get_logger("test"), logging.INFO, "FILE_EVENT", value=1
    )
    for handler in logger.handlers:
        handler.flush()
    line = log_file.read_text(encoding="utf-8").splitlines()[0]
    fields = line.split("\t")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", fields[0])
    assert fields[1] == "INFO"
    assert fields[2] == APP_NAME
    assert fields[4] == f"{APP_NAME}.test"
    assert fields[5] == "FILE_EVENT"
    assert fields[6] == '{"value": 1}'


def test_setup_logging_does_not_duplicate_handlers(
    tmp_path: Path, clean_logger
) -> None:
    log_file = tmp_path / "app.log"
    logging_config.setup_logging(log_file=log_file)
    logger = logging_config.setup_logging(log_file=log_file)
    assert len(logger.handlers) == 2


def test_setup_logging_survives_unavailable_file(
    tmp_path: Path, clean_logger
) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    logger = logging_config.setup_logging(log_file=blocker / "app.log")
    assert len(logger.handlers) == 1


def test_generate_matrices_logs_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        assert generate_matrix.main(["generate_matrix.py", "3"]) == 0
    assert has_event(caplog, logging.INFO, "MATRICES_GENERATED")
    assert has_event(caplog, logging.DEBUG, "MATRIX_WRITTEN")


def test_invalid_arguments_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        assert generate_matrix.main(["generate_matrix.py"]) == 1
        assert verify.main(["verify.py"]) == 1
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2


def test_read_matrix_failure_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME), pytest.raises(OSError):
        matrix_io.read_matrix(tmp_path / "missing.txt")
    assert has_event(caplog, logging.ERROR, "MATRIX_READ_FAILED")


def write_triplet(tmp_path: Path, shift: float) -> list[str]:
    a = np.eye(3) * 2
    b = np.arange(9.0).reshape(3, 3)
    paths = [tmp_path / name for name in ("a.txt", "b.txt", "c.txt")]
    for path, matrix in zip(paths, (a, b, a @ b + shift), strict=True):
        matrix_io.write_matrix(path, matrix)
    return ["verify.py", *map(str, paths)]


def test_verify_logs_success(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        verify.main(write_triplet(tmp_path, 0.0))
    assert has_event(caplog, logging.INFO, "VERIFY_PASSED")
    assert not has_event(caplog, logging.ERROR, "VERIFY_FAILED")


def test_verify_logs_failure_with_difference(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        verify.main(write_triplet(tmp_path, 1.0))
    record = next(r for r in caplog.records if "VERIFY_FAILED" in r.getMessage())
    assert record.levelno == logging.ERROR
    assert '"max_difference": 1.0' in record.getMessage()


def test_verify_shape_mismatch_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME), pytest.raises(ValueError):
        verify.is_correct(np.eye(3), np.eye(3), np.eye(2))
    assert has_event(caplog, logging.ERROR, "VERIFY_SHAPE_MISMATCH")


def test_bad_execution_time_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        assert run_experiments.parse_execution_time("Execution time: abc") is None
    assert has_event(caplog, logging.WARNING, "TIME_PARSE_FAILED")


def test_missing_program_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(run_experiments, "PROGRAM_PATH", "no_such_program.exe")
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME), pytest.raises(
        FileNotFoundError
    ):
        run_experiments.run_program(16, 0)
    assert has_event(caplog, logging.ERROR, "PROGRAM_NOT_FOUND")


@pytest.mark.parametrize(
    ("output", "level", "event"),
    [
        ("Execution time: 0.5 sec", logging.INFO, "EXPERIMENT_FINISHED"),
        ("nothing useful", logging.ERROR, "EXECUTION_TIME_MISSING"),
    ],
)
def test_run_experiment_logs_result(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    output: str,
    level: int,
    event: str,
) -> None:
    monkeypatch.setattr(run_experiments, "generate_matrices", lambda size: None)
    monkeypatch.setattr(run_experiments, "run_program", lambda block, kernel: output)
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        run_experiments.run_experiment(200, 16, 1)
    assert has_event(caplog, logging.DEBUG, "EXPERIMENT_STARTED")
    assert has_event(caplog, level, event)


def make_results(path: Path) -> None:
    rows = [
        [n, block, kernel, 1, 1.0 + n / 100 + block / 100 - 0.3 * kernel]
        for n in (200, 400)
        for block in (16, 32)
        for kernel in (0, 1)
    ]
    columns = ["N", "block_size", "kernel_type", "run", "time_seconds"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def test_load_results_logs_counts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "res.csv"
    make_results(path)
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        analyze_results.load_and_aggregate(str(path))
    record = next(r for r in caplog.records if "RESULTS_LOADED" in r.getMessage())
    assert '"rows": 8' in record.getMessage()


def test_load_missing_results_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME), pytest.raises(OSError):
        analyze_results.load_and_aggregate(str(tmp_path / "nope.csv"))
    assert has_event(caplog, logging.ERROR, "RESULTS_READ_FAILED")


def test_missing_speedup_sizes_are_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "res.csv"
    make_results(path)
    df = analyze_results.load_and_aggregate(str(path))
    df = df[~((df["N"] == 200) & (df["block_size"] == 32) & (df["kernel_type"] == 1))]
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        analyze_results.compute_speedups(df, 32)
    assert has_event(caplog, logging.WARNING, "SPEEDUP_SIZES_MISSING")


def test_plots_are_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(analyze_results, "PLOTS_DIR", tmp_path / "plots")
    path = tmp_path / "res.csv"
    make_results(path)
    df = analyze_results.load_and_aggregate(str(path))
    analyze_results.setup_style()
    analyze_results.ensure_plots_dir()
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        analyze_results.plot_comparison(df)
        analyze_results.plot_speedup_vs_basic(df)
    saved = [r for r in caplog.records if "PLOT_SAVED" in r.getMessage()]
    assert len(saved) == 2
    assert (tmp_path / "plots" / "time_comparison.png").exists()

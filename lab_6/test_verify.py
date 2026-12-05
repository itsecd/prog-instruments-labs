"""Unit tests for verify."""

from pathlib import Path

import numpy as np
import pytest

import verify
from matrix_io import write_matrix


@pytest.fixture
def matrices() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.random((4, 4)), rng.random((4, 4))


@pytest.mark.parametrize(
    ("shift", "expected"),
    [
        (0.0, True),
        (1e-7, True),
        (1e-3, False),
        (1.0, False),
    ],
)
def test_is_correct_depends_on_tolerance(
    matrices: tuple[np.ndarray, np.ndarray], shift: float, expected: bool
) -> None:
    a, b = matrices
    assert verify.is_correct(a, b, a @ b + shift) is expected


def test_is_correct_returns_plain_bool(matrices: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = matrices
    assert type(verify.is_correct(a, b, a @ b)) is bool


def test_is_correct_rejects_wrong_shape(
    matrices: tuple[np.ndarray, np.ndarray],
) -> None:
    a, b = matrices
    with pytest.raises(ValueError, match="shape"):
        verify.is_correct(a, b, np.zeros((3, 3)))


@pytest.mark.parametrize(
    "argv", [["verify.py"], ["verify.py", "a", "b"], ["verify.py"] + ["x"] * 4]
)
def test_main_wrong_argument_count(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert verify.main(argv) == 1
    assert "Usage" in capsys.readouterr().out


def write_case(directory: Path, result_shift: float) -> list[str]:
    rng = np.random.default_rng(1)
    a, b = rng.random((3, 3)), rng.random((3, 3))
    paths = [directory / name for name in ("a.txt", "b.txt", "c.txt")]
    for path, matrix in zip(paths, (a, b, a @ b + result_shift), strict=True):
        write_matrix(path, matrix)
    return ["verify.py", *map(str, paths)]


def test_main_reports_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert verify.main(write_case(tmp_path, 0.0)) == 0
    assert "passed" in capsys.readouterr().out


def test_main_reports_failure_with_difference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert verify.main(write_case(tmp_path, 0.5)) == 0
    out = capsys.readouterr().out
    assert "failed" in out
    assert "Max difference: 0.5" in out


def test_main_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        verify.main(
            ["verify.py", str(tmp_path / "x"), str(tmp_path / "y"), str(tmp_path / "z")]
        )

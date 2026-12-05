"""Unit tests for generate_matrix."""

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import generate_matrix
from config import MATRIX_A_FILE, MATRIX_B_FILE
from matrix_io import read_matrix


def test_generate_writes_both_matrices_with_float32_values() -> None:
    with mock.patch("generate_matrix.write_matrix") as write:
        generate_matrix.generate_matrices(5)

    assert [call.args[0] for call in write.call_args_list] == [
        MATRIX_A_FILE,
        MATRIX_B_FILE,
    ]
    for call in write.call_args_list:
        matrix = call.args[1]
        assert matrix.shape == (5, 5)
        assert matrix.dtype == np.float32
        assert ((matrix >= 0) & (matrix < 1)).all()


def test_generate_makes_independent_matrices(workdir: Path) -> None:
    generate_matrix.generate_matrices(6)
    a = read_matrix(workdir / MATRIX_A_FILE)
    b = read_matrix(workdir / MATRIX_B_FILE)
    assert a.shape == b.shape == (6, 6)
    assert not np.array_equal(a, b)


def test_main_generates_files_and_prints_size(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert generate_matrix.main(["generate_matrix.py", "4"]) == 0
    assert "N=4" in capsys.readouterr().out
    assert (workdir / MATRIX_A_FILE).read_text().splitlines()[0] == "4"
    assert (workdir / MATRIX_B_FILE).exists()


@pytest.mark.parametrize(
    "argv", [["generate_matrix.py"], ["generate_matrix.py", "1", "2"]]
)
def test_main_wrong_argument_count_creates_nothing(
    workdir: Path, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert generate_matrix.main(argv) == 1
    assert "Usage" in capsys.readouterr().out
    assert list(workdir.iterdir()) == []


def test_main_rejects_non_numeric_size(workdir: Path) -> None:
    with pytest.raises(ValueError):
        generate_matrix.main(["generate_matrix.py", "abc"])

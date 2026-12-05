"""Unit tests for matrix_io."""

from pathlib import Path

import numpy as np
import pytest

from matrix_io import read_matrix, write_matrix


def test_write_puts_size_on_first_line(tmp_path: Path) -> None:
    path = tmp_path / "m.txt"
    write_matrix(path, np.zeros((3, 3), dtype=np.float32))
    lines = path.read_text().splitlines()
    assert lines[0] == "3"
    assert len(lines) == 4


def test_write_uses_six_decimal_digits(tmp_path: Path) -> None:
    path = tmp_path / "m.txt"
    write_matrix(path, np.array([[0.5, 1.0], [2.0, 3.14159265]]))
    assert path.read_text().splitlines()[1:] == [
        "0.500000 1.000000",
        "2.000000 3.141593",
    ]


@pytest.mark.parametrize("size", [1, 2, 7, 50])
def test_roundtrip_keeps_values(tmp_path: Path, size: int) -> None:
    matrix = np.random.default_rng(size).random((size, size))
    path = tmp_path / "m.txt"

    write_matrix(path, matrix)

    restored = read_matrix(path)
    assert restored.reshape(size, size) == pytest.approx(matrix, abs=1e-6)


def test_functions_accept_str_and_path(tmp_path: Path) -> None:
    matrix = np.eye(2)
    write_matrix(str(tmp_path / "a.txt"), matrix)
    write_matrix(tmp_path / "b.txt", matrix)
    assert np.array_equal(
        read_matrix(tmp_path / "a.txt"), read_matrix(str(tmp_path / "b.txt"))
    )


def test_read_skips_header_row(tmp_path: Path) -> None:
    path = tmp_path / "m.txt"
    path.write_text("2\n1 2\n3 4\n")
    assert np.array_equal(read_matrix(path), np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_read_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        read_matrix(tmp_path / "missing.txt")


def test_read_malformed_file_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "m.txt"
    path.write_text("2\n1 two\n3 4\n")
    with pytest.raises(ValueError):
        read_matrix(path)

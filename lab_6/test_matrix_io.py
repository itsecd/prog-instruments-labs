import numpy as np
import pytest

from lab_6 import matrixGenerate, matrix_io, matrinxMultiVerification


def test_read_matrix_ignores_cpp_metadata(tmp_path):
    source = tmp_path / "matrixResult.txt"
    source.write_text("2\n-1 0\n2 3\n\nVolume: 2\nTime: 0.01\n", encoding="utf-8")

    np.testing.assert_array_equal(matrix_io.read_matrix(source), [[-1, 0], [2, 3]])


@pytest.mark.parametrize(
    "content",
    ["wrong header\n1 2", "2\n1 2\n3", "1\nnot an integer"],
    ids=["header", "ragged-rows", "not-an-integer"],
)
def test_read_matrix_rejects_malformed_content(tmp_path, content):
    source = tmp_path / "bad.txt"
    source.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        matrix_io.read_matrix(source)


def test_read_matrix_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        matrix_io.read_matrix(tmp_path / "missing.txt")


@pytest.mark.parametrize(
    ("matrix", "size", "text"),
    [
        (np.empty((0, 0), dtype=int), 0, "0\n"),
        (np.array([[-4]]), 1, "1\n-4"),
        (np.array([[2, -3], [0, 5]]), 2, "2\n2 -3\n0 5"),
    ],
    ids=["empty", "one-value", "square"],
)
def test_write_matrix_preserves_file_format(tmp_path, matrix, size, text):
    destination = tmp_path / "matrix.txt"

    matrix_io.write_matrix(destination, matrix, size)

    assert destination.read_text(encoding="utf-8") == text


def test_old_helpers_accept_keyword_arguments(tmp_path):
    path = str(tmp_path / "legacy.txt")
    matrix = np.array([[7, 8], [9, 10]])

    matrixGenerate.writeMatrix(filePath=path, matrix=matrix, size=2)

    np.testing.assert_array_equal(
        matrinxMultiVerification.readMatrixFromFile(filePath=path), matrix
    )

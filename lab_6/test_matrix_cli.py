import sys

import numpy as np
import pytest

from lab_6 import matrixGenerate as generator
from lab_6 import matrinxMultiVerification as verifier


@pytest.fixture
def factors(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("2\n1 2\n3 4", encoding="utf-8")
    second.write_text("2\n0 -1\n1 2", encoding="utf-8")
    return first, second


@pytest.mark.parametrize(
    ("result_text", "matches"),
    [("2\n2 3\n4 5", True), ("2\n2 3\n4 6", False), ("1\n2", False)],
    ids=["correct", "different-value", "different-shape"],
)
def test_verify_product(factors, tmp_path, result_text, matches):
    expected_path = tmp_path / "result.txt"
    expected_path.write_text(result_text, encoding="utf-8")

    assert verifier.verify_product(*factors, expected_path) is matches


def test_matrix_generate_shape_and_range():
    matrix = generator.matrixGenerate(8)

    assert matrix.shape == (8, 8)
    assert np.issubdtype(matrix.dtype, np.integer)
    assert np.all((-1000 <= matrix) & (matrix < 1000))


def test_generator_main_writes_two_matrices_from_stub(tmp_path, monkeypatch, capsys):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    matrices = iter([np.array([[4]]), np.array([[-3]])])
    sizes = []

    def generate(size):
        sizes.append(size)
        return next(matrices)

    monkeypatch.setattr(generator, "matrixGenerate", generate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["matrixGenerate.py", "-s", "1", "-m1", str(first), "-m2", str(second)],
    )

    generator.main()

    assert sizes == [1, 1]
    assert first.read_text(encoding="utf-8") == "1\n4"
    assert second.read_text(encoding="utf-8") == "1\n-3"
    assert str(second) in capsys.readouterr().out


def test_generator_main_reports_write_error(tmp_path, monkeypatch, capsys):
    missing_parent = tmp_path / "missing" / "first.txt"
    second = tmp_path / "second.txt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "matrixGenerate.py",
            "-s",
            "1",
            "-m1",
            str(missing_parent),
            "-m2",
            str(second),
        ],
    )

    generator.main()

    assert "[ERROR]" in capsys.readouterr().out
    assert not second.exists()


@pytest.mark.parametrize(
    ("matches", "message"),
    [(True, "Matrixes are equal"), (False, "Matrixes are`t equal")],
)
def test_verifier_main_reports_status(matches, message, monkeypatch, capsys):
    def check_files(first, second, result):
        assert (first, second, result) == (
            "matrix1.txt",
            "matrix2.txt",
            "matrixResult.txt",
        )
        return matches

    monkeypatch.setattr(verifier, "verify_product", check_files)

    verifier.main()

    assert message in capsys.readouterr().out


def test_verifier_main_reports_missing_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    verifier.main()

    assert "[ERROR] => Fail to read matrix" in capsys.readouterr().out

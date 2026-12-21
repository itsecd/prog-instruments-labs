"""Регрессионные тесты исходной функциональности лабораторной."""

import contextlib
import io
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import lab2


class NumericalMethodsTests(unittest.TestCase):
    def setUp(self):
        self.matrix = np.array([
            [4.0, 1.0, 0.0],
            [1.0, 4.0, 1.0],
            [0.0, 1.0, 4.0],
        ])
        self.rhs = np.ones(3)

    def test_gauss_original_system(self):
        expected = np.array([3 / 14, 1 / 7, 3 / 14])
        np.testing.assert_allclose(
            lab2.gauss_solve(self.matrix, self.rhs), expected
        )

    def test_gauss_pivot_swap(self):
        matrix = np.array([[0.0, 2.0], [1.0, 3.0]])
        rhs = np.array([4.0, 7.0])
        np.testing.assert_allclose(
            lab2.gauss_solve(matrix, rhs), np.linalg.solve(matrix, rhs)
        )

    def test_gauss_preserves_input(self):
        matrix_before = self.matrix.copy()
        rhs_before = self.rhs.copy()
        lab2.gauss_solve(self.matrix, self.rhs)
        np.testing.assert_array_equal(self.matrix, matrix_before)
        np.testing.assert_array_equal(self.rhs, rhs_before)

    def test_gauss_singular_matrix(self):
        with self.assertRaises(ValueError):
            lab2.gauss_solve(
                np.array([[1.0, 2.0], [2.0, 4.0]]), np.ones(2)
            )

    def test_hilbert_matrix(self):
        expected = np.array([
            [1.0, 1 / 2, 1 / 3],
            [1 / 2, 1 / 3, 1 / 4],
            [1 / 3, 1 / 4, 1 / 5],
        ])
        np.testing.assert_allclose(lab2.hilbert(3), expected)

    def test_hilbert_condition_numbers(self):
        values = lab2.hilbert_condition_numbers([2, 3, 4])
        np.testing.assert_allclose(values, [27, 748, 28375])

    def test_matrix_metric_reports(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            lab2.run_matrix_norms(self.matrix)
            lab2.run_condition_numbers(self.matrix)
        for expected in ("6.0000", "7.2111", "2.5714", "3.5779"):
            self.assertIn(expected, output.getvalue())

    def test_full_program_and_plot(self):
        output = io.StringIO()
        try:
            with patch.object(plt, "show") as show:
                with contextlib.redirect_stdout(output):
                    lab2.main()
            show.assert_called_once_with()
            axes = plt.gca()
            self.assertEqual(axes.get_yscale(), "log")
            line = axes.lines[0]
            np.testing.assert_array_equal(line.get_xdata(), range(2, 11))
            np.testing.assert_allclose(
                line.get_ydata(),
                lab2.hilbert_condition_numbers(range(2, 11)),
            )
            for task in range(1, 5):
                self.assertIn(f"Задание {task}:", output.getvalue())
            self.assertIn("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ", output.getvalue())
        finally:
            plt.close("all")


if __name__ == "__main__":
    unittest.main()

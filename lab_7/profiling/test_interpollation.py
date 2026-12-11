import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from interpollation import lagrange, least_squares, approx_poly, f_var2


def lagrange_reference(x, x_nodes, y_nodes):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        li = 1.0
        for j in range(n):
            if j != i:
                li *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * li
    return result


def least_squares_reference(x_nodes, y_nodes, degree):
    m = degree + 1
    A = np.zeros((m, m))
    b = np.zeros(m)
    for i in range(m):
        for j in range(m):
            A[i, j] = np.sum(x_nodes ** (i + j))
        b[i] = np.sum(y_nodes * (x_nodes ** i))
    return np.linalg.solve(A, b)


class TestInterpolationOptimization(unittest.TestCase):
    def setUp(self):
        self.x_nodes = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        self.y_nodes = np.array([0.0, 1.0, 2.0, 1.0, 0.0])

    def test_lagrange_scalar_and_vector(self):
        x_grid = np.linspace(-2.5, 2.5, 101)
        expected = np.array([lagrange_reference(x, self.x_nodes, self.y_nodes) for x in x_grid])
        actual = lagrange(x_grid, self.x_nodes, self.y_nodes)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(lagrange(0.5, self.x_nodes, self.y_nodes), lagrange_reference(0.5, self.x_nodes, self.y_nodes))

    def test_lagrange_runge_nodes(self):
        x_nodes_r = np.linspace(-2.0, 2.0, 15)
        y_nodes_r = f_var2(x_nodes_r)
        x_true = np.linspace(-2.0, 2.0, 300)
        expected = np.array([lagrange_reference(x, x_nodes_r, y_nodes_r) for x in x_true])
        actual = lagrange(x_true, x_nodes_r, y_nodes_r)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    def test_least_squares_equivalence(self):
        expected_coeff = least_squares_reference(self.x_nodes, self.y_nodes, 2)
        actual_coeff = least_squares(self.x_nodes, self.y_nodes, 2)
        np.testing.assert_allclose(actual_coeff, expected_coeff, rtol=1e-12, atol=1e-12)
        x_test = np.linspace(-2.0, 2.0, 50)
        np.testing.assert_allclose(approx_poly(x_test, actual_coeff), approx_poly(x_test, expected_coeff))


if __name__ == "__main__":
    unittest.main()
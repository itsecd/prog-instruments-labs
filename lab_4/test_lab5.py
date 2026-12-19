import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import lab5
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


class InterpolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.nodes = np.linspace(-1, 1, 5, dtype=np.float64)
        self.values = lab5.f(self.nodes)

    def test_function(self) -> None:
        expected = [1 / 17, 0.2, 1.0, 0.2, 1 / 17]
        np.testing.assert_allclose(self.values, expected)

    def test_lagrange_at_nodes(self) -> None:
        for x, y in zip(self.nodes, self.values):
            self.assertAlmostEqual(lab5.lagrange(x, self.nodes, self.values), y)

    def test_lagrange_between_nodes(self) -> None:
        values = self.nodes**2 - 3 * self.nodes
        self.assertAlmostEqual(lab5.lagrange(0.25, self.nodes, values), -0.6875)

    def test_least_squares(self) -> None:
        values = 2 - 3 * self.nodes + 4 * self.nodes**2
        coefficients = lab5.least_squares(self.nodes, values, 2)
        np.testing.assert_allclose(coefficients, [2, -3, 4], atol=1e-12)

    def test_polynomial_order(self) -> None:
        actual = lab5.approx_poly(self.nodes, np.array([3.0, 2.0, 1.0]))
        np.testing.assert_allclose(actual, 3 + 2 * self.nodes + self.nodes**2)

    def test_main(self) -> None:
        plt.close("all")
        self.addCleanup(plt.close, "all")
        output = io.StringIO()
        with redirect_stdout(output), patch.object(plt, "show") as show:
            lab5.main()
        self.assertEqual(show.call_count, 2)
        self.assertEqual(output.getvalue().count("P_Lagr(x)"), 13)
        self.assertIn("Коэффициенты МНК", output.getvalue())
        figures = [plt.figure(number) for number in plt.get_fignums()]
        self.assertEqual([len(fig.axes[0].lines) for fig in figures], [4, 5])
        for fig in figures:
            line = fig.axes[0].lines[0]
            x = np.linspace(-1, 1, 300, dtype=np.float64)
            np.testing.assert_allclose(
                np.asarray(line.get_xdata(), dtype=np.float64), x
            )
            np.testing.assert_allclose(
                np.asarray(line.get_ydata(), dtype=np.float64), lab5.f(x)
            )

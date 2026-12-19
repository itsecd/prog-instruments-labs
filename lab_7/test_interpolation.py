import unittest

import baseline
import numpy as np
import optimized


class InterpolationTests(unittest.TestCase):
    def test_nodes(self) -> None:
        x, y = baseline.sample_function(15)
        np.testing.assert_array_equal(optimized.interpolate(x, x, y), y)

    def test_quadratic(self) -> None:
        x = np.array([-1.0, 0.0, 1.0])
        points = np.array([-1.25, 0.2, 0.7, 1.2])
        result = optimized.interpolate(points, x, x**2 + 3 * x)
        np.testing.assert_allclose(result, points**2 + 3 * points, atol=1e-12)

    def test_original_grids(self) -> None:
        for count in (5, 8, 11, 15):
            with self.subTest(count=count):
                x, y = baseline.sample_function(count)
                points = np.linspace(-1, 1, 300, dtype=np.float64)
                expected = baseline.interpolate(points, x, y)
                actual = optimized.interpolate(points, x, y)
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_empty_grid(self) -> None:
        x, y = baseline.sample_function(5)
        self.assertEqual(optimized.interpolate(np.array([]), x, y).size, 0)

    def test_single_node(self) -> None:
        result = optimized.interpolate(
            np.array([-2.0, 0.0, 2.0]), np.array([1.0]), np.array([7.0])
        )
        np.testing.assert_array_equal(result, [7, 7, 7])

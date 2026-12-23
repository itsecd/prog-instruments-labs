import unittest

from methods import df, f, fixed_point, newton, phi


class MethodTests(unittest.TestCase):
    def test_solutions(self):
        for start in (0.0, 0.5, 1.0):
            for result in (newton(f, df, start), fixed_point(phi, start)):
                root, steps, history = result
                with self.subTest(start=start, steps=steps):
                    self.assertIsNotNone(root)
                    self.assertLess(abs(f(root)), 1e-8)
                    self.assertEqual(len(history), steps + 1)
                    self.assertEqual(history[0], start)
                    self.assertEqual(history[-1], root)

    def test_zero_derivative(self):
        with self.assertRaises(ValueError):
            newton(f, lambda x: 0.0, 0.5)

    def test_newton_limit(self):
        with self.assertRaises(RuntimeError):
            newton(f, df, 0.5, max_iter=1)

    def test_fixed_point_limit(self):
        result = fixed_point(lambda x: x + 1, 0.0, max_iter=2)
        self.assertEqual(result, (None, 2, [0.0, 1.0, 2.0]))

    def test_divergence(self):
        root, steps, history = fixed_point(lambda x: float("inf"), 0.0)
        self.assertIsNone(root)
        self.assertEqual(steps, 1)
        self.assertEqual(history, [0.0, float("inf")])

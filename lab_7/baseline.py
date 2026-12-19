import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def f(x: FloatArray) -> FloatArray:
    return 1.0 / (1.0 + 16.0 * (x**2))


def lagrange(x: float | np.float64, x_nodes: FloatArray, y_nodes: FloatArray) -> float:
    result = 0.0
    for i, node in enumerate(x_nodes):
        basis = 1.0
        for j, other in enumerate(x_nodes):
            if i != j:
                basis *= (x - other) / (node - other)
        result += y_nodes[i] * basis
    return float(result)


def interpolate(
    points: FloatArray, x_nodes: FloatArray, y_nodes: FloatArray
) -> FloatArray:
    return np.array([lagrange(x, x_nodes, y_nodes) for x in points], dtype=np.float64)


def sample_function(count: int) -> tuple[FloatArray, FloatArray]:
    points = np.linspace(-1.0, 1.0, count, dtype=np.float64)
    return points, f(points)

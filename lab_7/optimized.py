import numpy as np
from baseline import FloatArray


def interpolate(
    points: FloatArray, x_nodes: FloatArray, y_nodes: FloatArray
) -> FloatArray:
    result = np.zeros_like(points, dtype=np.float64)
    for i, node in enumerate(x_nodes):
        basis = np.ones_like(points, dtype=np.float64)
        for j, other in enumerate(x_nodes):
            if i != j:
                basis *= (points - other) / (node - other)
        result += y_nodes[i] * basis
    return result

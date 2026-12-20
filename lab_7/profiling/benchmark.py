import cProfile
import io
import os
import pstats
import statistics
import sys
import time
import tracemalloc
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from interpollation import lagrange, least_squares, f_var2


def lagrange_before(x, x_nodes, y_nodes):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        li = 1.0
        for j in range(n):
            if j != i:
                li *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * li
    return result


def least_squares_before(x_nodes, y_nodes, degree):
    m = degree + 1
    A = np.zeros((m, m))
    b = np.zeros(m)
    for i in range(m):
        for j in range(m):
            A[i, j] = np.sum(x_nodes ** (i + j))
        b[i] = np.sum(y_nodes * (x_nodes ** i))
    return np.linalg.solve(A, b)


def workload_before(x_grid, x_nodes, y_nodes):
    y_interp = [lagrange_before(x, x_nodes, y_nodes) for x in x_grid]
    coeff = least_squares_before(x_nodes, y_nodes, 4)
    return y_interp, coeff


def workload_after(x_grid, x_nodes, y_nodes):
    y_interp = lagrange(x_grid, x_nodes, y_nodes)
    coeff = least_squares(x_nodes, y_nodes, 4)
    return y_interp, coeff


def measure(func, x_grid, x_nodes, y_nodes, runs=7):
    func(x_grid[:100], x_nodes, y_nodes)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        func(x_grid, x_nodes, y_nodes)
        times.append(time.perf_counter() - t0)

    tracemalloc.start()
    func(x_grid, x_nodes, y_nodes)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    pr = cProfile.Profile()
    pr.enable()
    func(x_grid, x_nodes, y_nodes)
    pr.disable()

    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("tottime").print_stats(15)
    return statistics.median(times), peak / (1024 * 1024), buf.getvalue()


if __name__ == "__main__":
    x_nodes = np.linspace(-2.0, 2.0, 15)
    y_nodes = f_var2(x_nodes)
    x_grid = np.linspace(-2.0, 2.0, 50000)

    med_before, mem_before, prof_before = measure(workload_before, x_grid, x_nodes, y_nodes)
    med_after, mem_after, prof_after = measure(workload_after, x_grid, x_nodes, y_nodes)

    out_dir = os.path.dirname(__file__)
    with open(os.path.join(out_dir, "before.txt"), "w", encoding="utf-8") as f:
        f.write(f"Median time (7 runs): {med_before:.6f} s\n")
        f.write(f"Peak tracemalloc: {mem_before:.2f} MiB\n\n")
        f.write(prof_before)

    with open(os.path.join(out_dir, "after.txt"), "w", encoding="utf-8") as f:
        f.write(f"Median time (7 runs): {med_after:.6f} s\n")
        f.write(f"Peak tracemalloc: {mem_after:.2f} MiB\n\n")
        f.write(prof_after)

    print(f"ДО:    {med_before:.6f} с | Пик RAM: {mem_before:.2f} МиБ")
    print(f"ПОСЛЕ: {med_after:.6f} с | Пик RAM: {mem_after:.2f} МиБ")
    print(f"Ускорение: {med_before / med_after:.2f}x")
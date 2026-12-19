import matplotlib.pyplot as plt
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


def least_squares(x_nodes: FloatArray, y_nodes: FloatArray, degree: int) -> FloatArray:
    size = degree + 1
    matrix = np.zeros((size, size))
    rhs = np.zeros(size)
    for i in range(size):
        for j in range(size):
            matrix[i, j] = np.sum(x_nodes ** (i + j))
        rhs[i] = np.sum(y_nodes * (x_nodes**i))
    return np.asarray(np.linalg.solve(matrix, rhs), dtype=np.float64)


def approx_poly(x: FloatArray, coeff: FloatArray) -> FloatArray:
    return np.asarray(np.polyval(coeff[::-1], x), dtype=np.float64)


def print_interpolation(x_nodes: FloatArray, y_nodes: FloatArray) -> None:
    x_extended = np.arange(
        x_nodes[0] - 0.5, x_nodes[-1] + 0.50001, 0.05, dtype=np.float64
    )
    y_lagrange_ext = interpolate(x_extended, x_nodes, y_nodes)

    print("\n--- Задание 1: Значения полинома Лагранжа (шаг 0.05, фрагмент) ---")
    for xi, yi in zip(x_extended[::5], y_lagrange_ext[::5]):
        print(f"x = {xi:6.2f} | P_Lagr(x) = {yi:10.4f}")


def print_comparison(
    x_nodes: FloatArray, y_nodes: FloatArray, coeff: FloatArray
) -> None:
    degree_base = len(coeff) - 1
    print(f"\n--- Задание 2: Коэффициенты МНК (степень k = {degree_base}) ---")
    print(f"g(x) = {coeff[0]:.4f} + ({coeff[1]:.4e})*x + ({coeff[2]:.4f})*x^2")

    print("\n--- Задание 3: Сравнение в узлах ---")
    print(
        f"{'x':<8} {'y (исх.)':<12} {'Интерполяция':<15} {'Погр. инт.':<12} {'Аппроксимация':<15} {'Погр. аппр.':<12}"
    )
    print("-" * 76)
    y_lagr_nodes = interpolate(x_nodes, x_nodes, y_nodes)
    y_appr_nodes = approx_poly(x_nodes, coeff)
    for i in range(len(x_nodes)):
        err_l = abs(y_lagr_nodes[i] - y_nodes[i])
        err_a = abs(y_appr_nodes[i] - y_nodes[i])
        print(
            f"{x_nodes[i]:<8.2f} {y_nodes[i]:<12.4f} {y_lagr_nodes[i]:<15.4f} {err_l:<12.2e} {y_appr_nodes[i]:<15.4f} {err_a:<12.4f}"
        )


def finish_plot(location: str = "best") -> None:
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(loc=location)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()


def plot_comparison(
    x_plot: FloatArray,
    y_true: FloatArray,
    x_nodes: FloatArray,
    y_nodes: FloatArray,
    coeff: FloatArray,
) -> None:
    y_plot_lagr = interpolate(x_plot, x_nodes, y_nodes)
    y_plot_appr = approx_poly(x_plot, coeff)

    plt.figure(figsize=(8, 5))
    plt.plot(x_plot, y_true, "k-", linewidth=2, label="Точная функция f(x)")
    plt.plot(x_nodes, y_nodes, "ko", markersize=8, label=f"Узлы (n = {len(x_nodes)})")
    plt.plot(
        x_plot,
        y_plot_lagr,
        "r-",
        linewidth=1.8,
        label=f"Интерполяция Лагранжа (deg={len(x_nodes) - 1})",
    )
    plt.plot(
        x_plot,
        y_plot_appr,
        "b--",
        linewidth=2,
        label=f"МНК аппроксимация (deg={len(coeff) - 1})",
    )
    plt.title("Интерполяция и аппроксимация f(x) = 1/(1+16x^2)")
    finish_plot()


def plot_runge(x_plot: FloatArray, y_true: FloatArray) -> None:
    plt.figure(figsize=(9, 5.5))
    plt.plot(x_plot, y_true, "k-", linewidth=2.5, label="Точная f(x)")
    for count, style in [(5, "g--"), (8, "c-."), (11, "m:"), (15, "r-")]:
        nodes, values = sample_function(count)
        curve = interpolate(x_plot, nodes, values)
        max_error = np.max(np.abs(curve - y_true))
        plt.plot(
            x_plot,
            curve,
            style,
            linewidth=1.8,
            label=f"Интерполяция n={count} (max err={max_error:.2f})",
        )
    plt.title("Феномен Рунге для функции f(x) = 1/(1+16x^2)")
    plt.ylim(-0.5, 2.5)
    finish_plot("upper right")


def main() -> None:
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №5. ВАРИАНТ 12")
    print("=" * 60)

    n_base = 5
    degree_base = 2
    x_nodes, y_nodes = sample_function(n_base)

    coeff = least_squares(x_nodes, y_nodes, degree_base)
    print_interpolation(x_nodes, y_nodes)
    print_comparison(x_nodes, y_nodes, coeff)
    x_plot, y_true = sample_function(300)
    plot_comparison(x_plot, y_true, x_nodes, y_nodes, coeff)
    plot_runge(x_plot, y_true)


if __name__ == "__main__":
    main()

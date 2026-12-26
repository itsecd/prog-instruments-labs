"""Лабораторная работа №5 (вариант 8): интерполяция и аппроксимация."""

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def validate_nodes(x_nodes: FloatArray, y_nodes: FloatArray) -> None:
    """Проверяет, что массивы узлов имеют подходящий размер и форму."""
    if x_nodes.ndim != 1 or y_nodes.ndim != 1:
        raise ValueError("Массивы узлов должны быть одномерными")
    if x_nodes.size != y_nodes.size:
        raise ValueError("Массивы x_nodes и y_nodes должны иметь одинаковую длину")
    if x_nodes.size < 2:
        raise ValueError("Для вычислений необходимо не менее двух узлов")
    if np.unique(x_nodes).size != x_nodes.size:
        raise ValueError("Значения x_nodes не должны повторяться")


def lagrange(x: float, x_nodes: FloatArray, y_nodes: FloatArray) -> float:
    """Вычисляет значение интерполяционного полинома Лагранжа в точке x."""
    validate_nodes(x_nodes, y_nodes)
    result = 0.0

    for i in range(x_nodes.size):
        basis_polynomial = 1.0
        for j in range(x_nodes.size):
            if j != i:
                basis_polynomial *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * basis_polynomial

    return float(result)


def lagrange_values(
    x_values: FloatArray,
    x_nodes: FloatArray,
    y_nodes: FloatArray,
) -> FloatArray:
    """Вычисляет значения полинома Лагранжа для массива точек."""
    return np.array([lagrange(x, x_nodes, y_nodes) for x in x_values])


def least_squares(
    x_nodes: FloatArray,
    y_nodes: FloatArray,
    degree: int,
) -> FloatArray:
    """
    Строит аппроксимирующий полином методом наименьших квадратов.

    Возвращает коэффициенты полинома от младшей степени к старшей.
    """
    validate_nodes(x_nodes, y_nodes)
    if degree < 0:
        raise ValueError("Степень полинома не может быть отрицательной")

    matrix_size = degree + 1
    matrix = np.zeros((matrix_size, matrix_size))
    right_side = np.zeros(matrix_size)

    for i in range(matrix_size):
        for j in range(matrix_size):
            matrix[i, j] = np.sum(x_nodes ** (i + j))
        right_side[i] = np.sum(y_nodes * x_nodes**i)

    return np.linalg.solve(matrix, right_side)


def approx_poly(x: FloatArray, coefficients: FloatArray) -> FloatArray:
    """Вычисляет значения аппроксимирующего полинома."""
    return np.polyval(coefficients[::-1], x)


def runge(x: FloatArray) -> FloatArray:
    """Вычисляет значения функции Рунге f(x) = 1 / (1 + 25*x^2)."""
    return 1.0 / (1.0 + 25.0 * x**2)


def print_comparison_table(
    x_nodes: FloatArray,
    y_nodes: FloatArray,
    coefficients: FloatArray,
) -> None:
    """Выводит сравнение интерполяции и аппроксимации в исходных узлах."""
    interpolated = lagrange_values(x_nodes, x_nodes, y_nodes)
    approximated = approx_poly(x_nodes, coefficients)

    print("\n--- Задание 3: Сравнение ---")
    print(
        f"{'Узел x':<8} {'y (исх.)':<10} {'Интерполяция':<15} "
        f"{'Аппроксимация':<15} {'Инт. ошибка':<15} {'Аппр. ошибка':<15}"
    )
    print("-" * 80)

    for x, y_expected, y_interpolated, y_approximated in zip(
        x_nodes,
        y_nodes,
        interpolated,
        approximated,
    ):
        interpolation_error = abs(y_expected - y_interpolated)
        approximation_error = abs(y_expected - y_approximated)
        print(
            f"{x:<8.2f} {y_expected:<10.2f} {y_interpolated:<15.6f} "
            f"{y_approximated:<15.6f} {interpolation_error:<15.2e} "
            f"{approximation_error:<15.2e}"
        )


def finalize_plot(title: str) -> None:
    """Оформляет и отображает текущий график."""
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.show()


def demonstrate_interpolation_and_approximation() -> None:
    """Выполняет задания 1–4 с исходными узлами варианта 8."""
    x_nodes = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    y_nodes = np.array([0.0, 0.2, 0.5, 0.8, 1.0, 1.2])
    x_plot = np.linspace(-0.5, 1.5, 200)
    degree = 2

    print("\n--- Задание 1: Интерполяция Лагранжа ---")
    print("Узлы: x =", x_nodes)
    print("Значения: y =", y_nodes)

    y_lagrange = lagrange_values(x_plot, x_nodes, y_nodes)
    coefficients = least_squares(x_nodes, y_nodes, degree)
    y_approx = approx_poly(x_plot, coefficients)

    print("\n--- Задание 2: Аппроксимация МНК ---")
    print(f"Степень полинома: {degree}")
    print(f"Коэффициенты (от младшей к старшей): {coefficients}")

    print_comparison_table(x_nodes, y_nodes, coefficients)

    print("\n--- Задание 4: Графики ---")
    plt.figure(figsize=(8, 5))
    plt.plot(x_nodes, y_nodes, "ko", markersize=8, label="Узлы")
    plt.plot(
        x_plot,
        y_lagrange,
        "r-",
        linewidth=2,
        label="Интерполяция Лагранжа",
    )
    plt.plot(
        x_plot,
        y_approx,
        "b--",
        linewidth=2,
        label=f"Аппроксимация (степень {degree})",
    )
    finalize_plot("Интерполяция и аппроксимация")


def demonstrate_runge_phenomenon() -> None:
    """Демонстрирует феномен Рунге на равномерных сетках."""
    print("\n--- Задание 5: Феномен Рунге ---")
    node_counts = [5, 8, 11, 15]
    x_exact = np.linspace(-1, 1, 300)

    plt.figure(figsize=(8, 5))
    plt.plot(
        x_exact,
        runge(x_exact),
        "k-",
        linewidth=2,
        label="Исходная функция",
    )

    for node_count in node_counts:
        x_nodes = np.linspace(-1, 1, node_count)
        y_nodes = runge(x_nodes)
        y_interpolated = lagrange_values(x_exact, x_nodes, y_nodes)
        plt.plot(
            x_exact,
            y_interpolated,
            "--",
            label=f"Интерполяция n={node_count}",
        )

    finalize_plot("Феномен Рунге: интерполяция функции 1/(1+25x^2)")


def main() -> None:
    """Последовательно запускает все задания лабораторной работы."""
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №5 (Вариант 8)")
    print("=" * 60)

    demonstrate_interpolation_and_approximation()
    demonstrate_runge_phenomenon()

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    main()

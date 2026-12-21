import numpy as np
import matplotlib.pyplot as plt


x_nodes = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
y_nodes = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
degree = 2


def lagrange(x, x_nodes, y_nodes):
    """Вычислить полином Лагранжа для точки или сразу для сетки."""
    x = np.asarray(x, dtype=float)
    nodes = np.asarray(x_nodes, dtype=float)
    result = np.zeros_like(x)

    for i, value in enumerate(y_nodes):
        # Один набор знаменателей для всех точек сетки.
        mask = np.arange(len(nodes)) != i
        others = nodes[mask]
        factors = (x[..., np.newaxis] - others) / (nodes[i] - others)
        basis = np.prod(factors, axis=-1)
        result += value * basis

    return result[()] if result.ndim == 0 else result


def least_squares(x_nodes, y_nodes, degree):
    m = degree + 1
    A = np.zeros((m, m))
    b = np.zeros(m)
    for i in range(m):
        for j in range(m):
            A[i, j] = np.sum(x_nodes ** (i + j))
        b[i] = np.sum(y_nodes * (x_nodes ** i))
    coeff = np.linalg.solve(A, b)
    return coeff  # коэффициенты от младшей степени к старшей: [a0, a1, a2]


def approx_poly(x, coeff):
    # np.polyval ожидает коэффициенты от старшей к младшей
    return np.polyval(coeff[::-1], x)


def runge(x):
    return 1.0 / (1.0 + 25.0 * (x ** 2))


def interpolate_grid(grid, nodes, values):
    """Вычислить интерполяцию на сетке одним векторным вызовом."""
    return lagrange(grid, nodes, values)


def calculate_curves():
    """Выполнить все численные вычисления исходной лабораторной."""
    x_plot = np.arange(
        x_nodes[0] - 0.5, x_nodes[-1] + 0.5 + 0.05, 0.05
    )
    y_lagrange = interpolate_grid(x_plot, x_nodes, y_nodes)
    coeff = least_squares(x_nodes, y_nodes, degree)
    y_approx = approx_poly(x_plot, coeff)
    y_interp_nodes = interpolate_grid(x_nodes, x_nodes, y_nodes)
    y_approx_nodes = approx_poly(x_nodes, coeff)

    x_true = np.linspace(-1.0, 1.0, 300)
    y_true = runge(x_true)
    runge_curves = []
    for n in (5, 8, 11, 15):
        nodes = np.linspace(-1.0, 1.0, n)
        values = runge(nodes)
        runge_curves.append((n, interpolate_grid(x_true, nodes, values)))

    return (
        x_plot, y_lagrange, coeff, y_approx, y_interp_nodes,
        y_approx_nodes, x_true, y_true, runge_curves
    )


def main():
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №5 (ВАРИАНТ 2)")
    print("=" * 60)

    (
        x_plot, y_lagrange, coeff, y_approx, y_interp_nodes,
        y_approx_nodes, x_true, y_true, runge_curves
    ) = calculate_curves()

    print("\n--- Задание 1: Интерполяция Лагранжа ---")
    print("Узлы: x =", x_nodes)
    print("Значения: y =", y_nodes)

    print("\n--- Задание 2: Аппроксимация МНК ---")
    print(f"Степень полинома: {degree}")
    print(f"Коэффициенты (от младшей к старшей): {coeff}")

    print("\n--- Задание 3: Сравнение в узлах ---")

    header = f"{'Узел x':<10} {'y (исх.)':<12} {'Интерполяция':<16} {'Аппроксимация':<16} {'|y - Interp|':<14} {'|y - Approx|':<14}"
    print(header)
    print("-" * len(header))

    for x, y_node, y_int, y_app in zip(x_nodes, y_nodes, y_interp_nodes, y_approx_nodes):
        err_int = abs(y_node - y_int)
        err_app = abs(y_node - y_app)
        print(f"{x:<10.2f} {y_node:<12.2f} {y_int:<16.6f} {y_app:<16.6f} {err_int:<14.2e} {err_app:<14.2e}")

    print("\n--- Задание 4: Построение графиков ---")

    plt.figure(figsize=(8, 5))
    plt.plot(x_nodes, y_nodes, 'ko', markersize=8, label='Узлы данных')
    plt.plot(x_plot, y_lagrange, 'r-', linewidth=2, label='Интерполяция Лагранжа')
    plt.plot(x_plot, y_approx, 'b--', linewidth=2, label=f'Аппроксимация МНК (степень {degree})')

    plt.title('Интерполяция и аппроксимация (Вариант 2)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print("\n--- Задание 5: Феномен Рунге ---")

    plt.figure(figsize=(9, 5))
    plt.plot(x_true, y_true, 'k-', linewidth=2, label='Функция f(x) = 1/(1 + 25x²)')

    for n, y_interp_r in runge_curves:
        plt.plot(x_true, y_interp_r, '--', label=f'Интерполяция n={n}')

    plt.title('Феномен Рунге: интерполяция функции 1/(1+25x²)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.ylim(-0.5, 1.5)  # ограничение по Y для наглядности осцилляций на краях
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    main()

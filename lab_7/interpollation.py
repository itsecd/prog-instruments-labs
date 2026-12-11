import numpy as np
import matplotlib.pyplot as plt


def lagrange(x, x_nodes, y_nodes):
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)

    diff_nodes = x_nodes[:, None] - x_nodes[None, :]
    np.fill_diagonal(diff_nodes, 1.0)
    weights = y_nodes / np.prod(diff_nodes, axis=1)

    diff_x = x_arr[:, None, None] - x_nodes[None, None, :]
    n = len(x_nodes)
    mask = ~np.eye(n, dtype=bool)
    numerators = np.prod(np.where(mask, diff_x, 1.0), axis=2)

    res = numerators @ weights
    return float(res[0]) if np.ndim(x) == 0 else res


def least_squares(x_nodes, y_nodes, degree):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    V = np.vander(x_nodes, N=degree + 1, increasing=True)
    A = V.T @ V
    b = V.T @ y_nodes
    return np.linalg.solve(A, b)


def approx_poly(x, coeff):
    return np.polyval(coeff[::-1], x)


def f_var2(x):
    return 2.0 - np.abs(x)


def main():
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №5")
    print("КАТЮШИН Е.С. 6312-100503D")
    print("Вариант 2")
    print("=" * 60)

    x_nodes = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    y_nodes = np.array([0.0, 1.0, 2.0, 1.0, 0.0])

    x_start = x_nodes[0] - 0.5
    x_end = x_nodes[-1] + 0.5
    x_plot = np.arange(x_start, x_end + 1e-9, 0.05)
    y_lagrange = lagrange(x_plot, x_nodes, y_nodes)

    print("\n--- Задание 1: Интерполяция Лагранжа ---")
    print("Узлы: x =", x_nodes)
    print("Значения: y =", y_nodes)
    print(f"\nЗначения полинома на интервале [{x_start}, {x_end}] с шагом 0.05:")
    print(f"{'x':<10} {'P(x)':<15}")
    print("-" * 25)
    for x_val, y_val in zip(x_plot, y_lagrange):
        print(f"{x_val:<10.2f} {y_val:<15.6f}")

    degree = 2
    coeff = least_squares(x_nodes, y_nodes, degree)
    y_approx = approx_poly(x_plot, coeff)

    print("\n--- Задание 2: Аппроксимация МНК ---")
    print(f"Степень полинома: {degree}")
    print(f"Коэффициенты (от младшей к старшей): {coeff}")

    print("\n--- Задание 3: Сравнение ---")
    y_interp_nodes = lagrange(x_nodes, x_nodes, y_nodes)
    y_approx_nodes = approx_poly(x_nodes, coeff)
    print(f"{'Узел x':<8} {'y (исх.)':<10} {'Интерполяция':<15} {'Аппроксимация':<15} {'Интерп. ош.':<15} {'Аппрокс. ош.':<15}")
    print("-" * 80)
    for x, y_true, y_int, y_app in zip(x_nodes, y_nodes, y_interp_nodes, y_approx_nodes):
        print(f"{x:<8.2f} {y_true:<10.2f} {y_int:<15.6f} {y_app:<15.6f} {abs(y_true-y_int):<15.2e} {abs(y_true-y_app):<15.6f}")

    print("\n--- Задание 4: Графики ---")
    plt.figure(figsize=(8, 5))
    plt.plot(x_nodes, y_nodes, 'ko', markersize=8, label='Узлы')
    plt.plot(x_plot, y_lagrange, 'r-', linewidth=2, label='Интерполяция Лагранжа')
    plt.plot(x_plot, y_approx, 'b--', linewidth=2, label=f'Аппроксимация (степень {degree})')
    plt.title('Интерполяция и аппроксимация')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    plt.savefig('lab5_interp_approx.png', dpi=300, bbox_inches='tight')
    print("График сохранён в файл: lab5_interp_approx.png")
    plt.show()

    print("\n--- Задание 5: Феномен Рунге ---")
    n_values = [5, 8, 11, 15]
    plt.figure(figsize=(8, 5))
    x_true = np.linspace(-2, 2, 300)
    y_true = f_var2(x_true)
    plt.plot(x_true, y_true, 'k-', linewidth=2, label='Исходная функция (2 - |x|)')

    for n in n_values:
        x_nodes_r = np.linspace(-2, 2, n)
        y_nodes_r = f_var2(x_nodes_r)
        y_interp_r = lagrange(x_true, x_nodes_r, y_nodes_r)
        plt.plot(x_true, y_interp_r, '--', label=f'Интерполяция n={n}')

    plt.title('Феномен Рунге: интерполяция функции')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.ylim(-1.0, 3.0)
    plt.legend()
    plt.grid(True)
    plt.savefig('lab5_runge.png', dpi=300, bbox_inches='tight')
    print("График сохранён в файл: lab5_runge.png")
    plt.show()

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    main()
import numpy as np
import matplotlib.pyplot as plt

# =============================================================
# Определение системы уравнений и матрицы Якоби:
# f1 = x^2 + y^2 - 1 = 0
# f2 = x^2 - y^2 = 0
# =============================================================

def F(x):
    return np.array([
        x[0]**2 + x[1]**2 - 1.0,
        x[0]**2 - x[1]**2
    ])

def J(x):
    return np.array([
        [2.0 * x[0],  2.0 * x[1]],
        [2.0 * x[0], -2.0 * x[1]]
    ])

# =============================================================
# ЗАДАНИЕ 1: Решение системы многомерным методом Ньютона
# =============================================================

def newton_system(F, J, x0, eps=1e-8, max_iter=100):
    x = x0.astype(float).copy()
    history = [x.copy()]
    for i in range(max_iter):
        Fx = F(x)
        if np.linalg.norm(Fx) < eps:
            return x, i, history
        
        Jx = J(x)
        if abs(np.linalg.det(Jx)) < 1e-15:
            raise ValueError("Матрица Якоби вырождена (det(J) ≈ 0)")
            
        delta = np.linalg.solve(Jx, -Fx)
        x_new = x + delta
        history.append(x_new.copy())
        
        if np.linalg.norm(x_new - x) < eps:
            return x_new, i + 1, history
        x = x_new
    raise RuntimeError("Метод Ньютона не сошёлся за заданное число итераций")


def main():
    """Выполнить все задания исходной лабораторной работы."""
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №4 (ВАРИАНТ 2)")
    print("=" * 60)

    x0 = np.array([0.8, 0.5])
    root, iterations, history = newton_system(F, J, x0, eps=1e-8)

    print("\n--- Задание 1: Решение системы методом Ньютона ---")
    print(f"Начальное приближение: x0 = {x0}")
    print(f"Найденный корень: x = {root}")
    print(f"Число итераций: {iterations}")
    print(f"Невязка ||F(x)||: {np.linalg.norm(F(root)):.2e}")

    # =============================================================
    # ЗАДАНИЕ 2: Проверка точности с помощью scipy.optimize.fsolve
    # =============================================================

    try:
        from scipy.optimize import fsolve
        root_scipy = fsolve(F, x0)
        print("\n--- Задание 2: Проверка с помощью scipy.optimize.fsolve ---")
        print(f"Решение scipy: {root_scipy}")
        print(f"Невязка: {np.linalg.norm(F(root_scipy)):.2e}")
        print(f"Разница: {np.linalg.norm(root - root_scipy):.2e}")
    except ImportError:
        print("\n--- Задание 2: scipy не установлен. Пропускаем. ---")

    # =============================================================
    # ЗАДАНИЕ 3: Исследование сходимости для различных x0
    # =============================================================

    print("\n--- Задание 3: Исследование сходимости ---")
    header = f"{'Нач. x':<10} {'Нач. y':<10} {'Итераций':<10} {'Корень x':<14} {'Корень y':<14} {'Невязка':<12}"
    print(header)
    print("-" * len(header))

    starts = [
        (0.8, 0.5),    # Вариантная точка (I квадрант)
        (-0.8, 0.5),   # II квадрант
        (-0.8, -0.5),  # III квадрант
        (0.8, -0.5),   # IV квадрант
        (1.5, 1.5),    # Далёкая точка
        (0.1, 0.9)     # Вблизи осей
    ]

    for x_start, y_start in starts:
        try:
            x0_vec = np.array([x_start, y_start])
            root_tmp, it_tmp, _ = newton_system(F, J, x0_vec, eps=1e-8)
            res_tmp = np.linalg.norm(F(root_tmp))
            print(f"{x_start:<10.2f} {y_start:<10.2f} {it_tmp:<10} {root_tmp[0]:<14.6f} {root_tmp[1]:<14.6f} {res_tmp:<12.2e}")
        except Exception:
            print(f"{x_start:<10.2f} {y_start:<10.2f} {'не сошёлся':<10} {'-':<14} {'-':<14} {'-':<12}")

    # =============================================================
    # ЗАДАНИЕ 4: Визуализация линий уровня и сходимости
    # =============================================================

    print("\n--- Задание 4: График сходимости ---")

    x_vals = np.linspace(-1.5, 1.5, 200)
    y_vals = np.linspace(-1.5, 1.5, 200)
    X, Y = np.meshgrid(x_vals, y_vals)

    # Уравнения линий уровня:
    F1 = X**2 + Y**2 - 1.0  # Окружность
    F2 = X**2 - Y**2        # Две пересекающиеся прямые (y = x и y = -x)

    plt.figure(figsize=(8, 7))

    # Линии уровня
    cs1 = plt.contour(X, Y, F1, levels=[0], colors='blue', linewidths=2)
    cs2 = plt.contour(X, Y, F2, levels=[0], colors='green', linewidths=2)

    # Отображение шагов итераций
    hist = np.array(history)
    plt.plot(hist[:, 0], hist[:, 1], 'ro-', linewidth=1.5, markersize=5, label='Итерации Ньютона')
    plt.plot(root[0], root[1], 'ks', markersize=8, label=f'Корень ({root[0]:.4f}, {root[1]:.4f})')
    plt.plot(x0[0], x0[1], 'm*', markersize=10, label=f'Старт ({x0[0]}, {x0[1]})')

    # Подписи и оформление
    plt.title(r'Метод Ньютона для системы: $x^2 + y^2 = 1$, $x^2 - y^2 = 0$')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    main()

import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА №5 (ВАРИАНТ 2)")
print("=" * 60)

# =============================================================
# Исходные данные для Варианта 2:
# x = [-2, -1, 0, 1, 2], y = [0, 1, 2, 1, 0], k = 2
# =============================================================

x_nodes = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
y_nodes = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
degree = 2

# =============================================================
# ЗАДАНИЕ 1: Интерполяционный полином Лагранжа
# =============================================================

def lagrange(x, x_nodes, y_nodes):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        li = 1.0
        for j in range(n):
            if j != i:
                li *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * li
    return result

# Сетка с шагом 0.05 на интервале [x0 - 0.5, xn + 0.5]
x_plot = np.arange(x_nodes[0] - 0.5, x_nodes[-1] + 0.5 + 0.05, 0.05)
y_lagrange = [lagrange(x, x_nodes, y_nodes) for x in x_plot]

print("\n--- Задание 1: Интерполяция Лагранжа ---")
print("Узлы: x =", x_nodes)
print("Значения: y =", y_nodes)

# =============================================================
# ЗАДАНИЕ 2: Аппроксимация методом наименьших квадратов (МНК)
# =============================================================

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

coeff = least_squares(x_nodes, y_nodes, degree)

def approx_poly(x, coeff):
    # np.polyval ожидает коэффициенты от старшей к младшей
    return np.polyval(coeff[::-1], x)

y_approx = approx_poly(x_plot, coeff)

print("\n--- Задание 2: Аппроксимация МНК ---")
print(f"Степень полинома: {degree}")
print(f"Коэффициенты (от младшей к старшей): {coeff}")

# =============================================================
# ЗАДАНИЕ 3: Сравнение интерполяции и аппроксимации в узлах
# =============================================================

print("\n--- Задание 3: Сравнение в узлах ---")
y_interp_nodes = [lagrange(x, x_nodes, y_nodes) for x in x_nodes]
y_approx_nodes = approx_poly(x_nodes, coeff)

header = f"{'Узел x':<10} {'y (исх.)':<12} {'Интерполяция':<16} {'Аппроксимация':<16} {'|y - Interp|':<14} {'|y - Approx|':<14}"
print(header)
print("-" * len(header))

for x, y_true, y_int, y_app in zip(x_nodes, y_nodes, y_interp_nodes, y_approx_nodes):
    err_int = abs(y_true - y_int)
    err_app = abs(y_true - y_app)
    print(f"{x:<10.2f} {y_true:<12.2f} {y_int:<16.6f} {y_app:<16.6f} {err_int:<14.2e} {err_app:<14.2e}")

# =============================================================
# ЗАДАНИЕ 4: Визуализация интерполяции и аппроксимации
# =============================================================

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

# =============================================================
# ЗАДАНИЕ 5: Исследование феномена Рунге (для всех вариантов)
# =============================================================

print("\n--- Задание 5: Феномен Рунге ---")

def runge(x):
    return 1.0 / (1.0 + 25.0 * (x ** 2))

n_values = [5, 8, 11, 15]

plt.figure(figsize=(9, 5))
x_true = np.linspace(-1.0, 1.0, 300)
y_true = runge(x_true)
plt.plot(x_true, y_true, 'k-', linewidth=2, label='Функция f(x) = 1/(1 + 25x²)')

for n in n_values:
    x_nodes_r = np.linspace(-1.0, 1.0, n)
    y_nodes_r = runge(x_nodes_r)
    y_interp_r = [lagrange(x, x_nodes_r, y_nodes_r) for x in x_true]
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
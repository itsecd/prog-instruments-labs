import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА №5 (Вариант 8)")
print("=" * 60)

# ============================================================
# ЗАДАНИЕ 1: Интерполяционный полином Лагранжа
# ============================================================

def lagrange(x, x_nodes, y_nodes):
    """
    Вычисляет значение интерполяционного полинома Лагранжа в точке x.
    x_nodes, y_nodes - массивы узлов и значений.
    """
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        li = 1.0
        for j in range(n):
            if j != i:
                li *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * li
    return result

# Задаем узлы и значения по Варианту 8
x_nodes = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
y_nodes = np.array([0.0, 0.2, 0.5, 0.8, 1.0, 1.2])

# Строим интерполяционный полином на сетке
x_plot = np.linspace(-0.5, 1.5, 200)
y_lagrange = [lagrange(x, x_nodes, y_nodes) for x in x_plot]

print("\n--- Задание 1: Интерполяция Лагранжа ---")
print("Узлы: x =", x_nodes)
print("Значения: y =", y_nodes)

# ============================================================
# ЗАДАНИЕ 2: Аппроксимация методом наименьших квадратов
# ============================================================

def least_squares(x_nodes, y_nodes, degree):
    """
    Строит аппроксимирующий полином заданной степени методом наименьших квадратов.
    Возвращает коэффициенты полинома (от старшей степени к младшей).
    """
    # Система нормальных уравнений: A * coeff = b
    n = len(x_nodes)
    m = degree + 1
    A = np.zeros((m, m))
    b = np.zeros(m)
    for i in range(m):
        for j in range(m):
            A[i, j] = np.sum(x_nodes ** (i + j))
        b[i] = np.sum(y_nodes * (x_nodes ** i))
    coeff = np.linalg.solve(A, b)
    return coeff  # от младшей степени к старшей

degree = 2
coeff = least_squares(x_nodes, y_nodes, degree)

# Функция для вычисления аппроксимирующего полинома
def approx_poly(x, coeff):
    return np.polyval(coeff[::-1], x)  # np.polyval ожидает от старшей к младшей

y_approx = approx_poly(x_plot, coeff)

print("\n--- Задание 2: Аппроксимация МНК ---")
print(f"Степень полинома: {degree}")
print(f"Коэффициенты (от младшей к старшей): {coeff}")

# ============================================================
# ЗАДАНИЕ 3: Сравнение интерполяции и аппроксимации
# ============================================================

print("\n--- Задание 3: Сравнение ---")
# Вычисляем отклонения в узлах
y_interp_nodes = [lagrange(x, x_nodes, y_nodes) for x in x_nodes]
y_approx_nodes = approx_poly(x_nodes, coeff)
print(f"{'Узел x':<8} {'y (исх.)':<10} {'Интерполяция':<15} {'Аппроксимация':<15} {'Инт. ошибка':<15} {'Аппр. ошибка':<15}")
print("-" * 80)
for x, y_true, y_int, y_app in zip(x_nodes, y_nodes, y_interp_nodes, y_approx_nodes):
    print(f"{x:<8.2f} {y_true:<10.2f} {y_int:<15.6f} {y_app:<15.6f} {abs(y_true - y_int):<15.2e} {abs(y_true - y_app):<15.2e}")

# ============================================================
# ЗАДАНИЕ 4: Визуализация
# ============================================================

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
plt.show()

# ============================================================
# ЗАДАНИЕ 5 (ДОПОЛНИТЕЛЬНОЕ): Исследование феномена Рунге
# ============================================================

print("\n--- Задание 5: Феномен Рунге ---")
# Функция Рунге: f(x) = 1 / (1 + 25*x^2)
def runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)

# Интерполяция на равномерной сетке для разных n
n_values = [5, 8, 11, 15]
plt.figure(figsize=(8, 5))
x_true = np.linspace(-1, 1, 300)
y_true = runge(x_true)
plt.plot(x_true, y_true, 'k-', linewidth=2, label='Исходная функция')

for n in n_values:
    x_nodes_r = np.linspace(-1, 1, n)
    y_nodes_r = runge(x_nodes_r)
    y_interp_r = [lagrange(x, x_nodes_r, y_nodes_r) for x in x_true]
    plt.plot(x_true, y_interp_r, '--', label=f'Интерполяция n={n}')

plt.title('Феномен Рунге: интерполяция функции 1/(1+25x^2)')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()

print("\n" + "=" * 60)
print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
print("=" * 60)

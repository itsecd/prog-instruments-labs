import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА №6 (ВАРИАНТ 2)")
print("=" * 60)

# =============================================================
# Определение функции варианта 2 и ее производной:
# f(x) = cos(x), f'(x) = -sin(x)
# Точка дифференцирования: x0 = 0.5
# Отрезок интегрирования: [a, b] = [0, pi/2]
# =============================================================

def f(x):
    return np.cos(x)

def df_analytical(x):
    return -np.sin(x)

x0 = 0.5
a = 0.0
b = np.pi / 2.0
exact_integral = 1.0  # int_0^(pi/2) cos(x) dx = sin(pi/2) - sin(0) = 1

# =============================================================
# ЗАДАНИЕ 1: Численное дифференцирование
# =============================================================

def left_diff(f, x, h):
    return (f(x) - f(x - h)) / h

def right_diff(f, x, h):
    return (f(x + h) - f(x)) / h

def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)

h_values = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
exact_df = df_analytical(x0)

print(f"\n--- Задание 1: Численное дифференцирование ---")
print(f"x0 = {x0}, точное f'(x0) = {exact_df:.8f}")
print(f"{'h':<10} {'Левая':<15} {'Правая':<15} {'Центральная':<15} {'Погр. центр.':<15}")
print("-" * 72)

errors_central = []

for h in h_values:
    dl = left_diff(f, x0, h)
    dr = right_diff(f, x0, h)
    dc = central_diff(f, x0, h)
    err_c = abs(dc - exact_df)
    errors_central.append(err_c)
    print(f"{h:<10.0e} {dl:<15.8f} {dr:<15.8f} {dc:<15.8f} {err_c:<15.2e}")

opt_idx = np.argmin(errors_central)
print(f"\nОптимальный шаг h = {h_values[opt_idx]:.0e} (минимальная ошибка: {errors_central[opt_idx]:.2e})")

# =============================================================
# ЗАДАНИЕ 2: График погрешности дифференцирования
# =============================================================

print("\n--- Задание 2: График погрешности дифференцирования ---")

plt.figure(figsize=(8, 5))
plt.loglog(h_values, errors_central, 'o-', color='red', linewidth=2, label='Центральная разность')
plt.title('Зависимость погрешности центральной разности от шага h')
plt.xlabel('Шаг h')
plt.ylabel('Абсолютная погрешность')
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

# =============================================================
# ЗАДАНИЕ 3: Численное интегрирование
# =============================================================

def rectangle_left(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b - h, n)
    return h * np.sum(f(x))

def rectangle_right(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a + h, b, n)
    return h * np.sum(f(x))

def rectangle_mid(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a + h / 2.0, b - h / 2.0, n)
    return h * np.sum(f(x))

def trapezoidal(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    return h * (0.5 * f(a) + np.sum(f(x[1:-1])) + 0.5 * f(b))

def simpson(f, a, b, n):
    if n % 2 == 1:
        n += 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    return (h / 3.0) * (f(a) + f(b) + 4.0 * np.sum(f(x[1:-1:2])) + 2.0 * np.sum(f(x[2:-1:2])))

n_values = [2, 4, 8, 16, 32, 64]

print("\n--- Задание 3: Численное интегрирование ---")
print(f"Интеграл cos(x) от {a} до pi/2 (точное: {exact_integral:.8f})")
print(f"{'n':<6} {'Левые':<13} {'Правые':<13} {'Средние':<13} {'Трапеции':<13} {'Симпсон':<13}")
print("-" * 75)

for n in n_values:
    il = rectangle_left(f, a, b, n)
    ir = rectangle_right(f, a, b, n)
    im = rectangle_mid(f, a, b, n)
    it = trapezoidal(f, a, b, n)
    isim = simpson(f, a, b, n)
    print(f"{n:<6d} {il:<13.8f} {ir:<13.8f} {im:<13.8f} {it:<13.8f} {isim:<13.8f}")

# =============================================================
# ЗАДАНИЕ 4: Сравнение погрешностей интегрирования
# =============================================================

print("\n--- Задание 4: Сравнение погрешностей интегрирования ---")
print(f"{'n':<6} {'Погр. лев.':<15} {'Погр. прав.':<15} {'Погр. сред.':<15} {'Погр. трап.':<15} {'Погр. Симпс.':<15}")
print("-" * 82)

errors_left = []
errors_right = []
errors_mid = []
errors_trap = []
errors_simp = []

for n in n_values:
    il = rectangle_left(f, a, b, n)
    ir = rectangle_right(f, a, b, n)
    im = rectangle_mid(f, a, b, n)
    it = trapezoidal(f, a, b, n)
    isim = simpson(f, a, b, n)

    el = abs(il - exact_integral)
    er = abs(ir - exact_integral)
    em = abs(im - exact_integral)
    et = abs(it - exact_integral)
    es = abs(isim - exact_integral)

    errors_left.append(el)
    errors_right.append(er)
    errors_mid.append(em)
    errors_trap.append(et)
    errors_simp.append(es)

    print(f"{n:<6d} {el:<15.2e} {er:<15.2e} {em:<15.2e} {et:<15.2e} {es:<15.2e}")

plt.figure(figsize=(9, 6))
plt.loglog(n_values, errors_left, 'o-', label='Левые прямоугольники O(h)')
plt.loglog(n_values, errors_right, 's-', label='Правые прямоугольники O(h)')
plt.loglog(n_values, errors_mid, 'd-', label='Средние прямоугольники O(h²)')
plt.loglog(n_values, errors_trap, '^-', label='Трапеции O(h²)')
plt.loglog(n_values, errors_simp, '*-', label='Симпсон O(h⁴)')

plt.title('Сравнение погрешностей методов интегрирования')
plt.xlabel('Число интервалов n')
plt.ylabel('Абсолютная погрешность')
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
print("=" * 60)
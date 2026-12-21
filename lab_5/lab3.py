import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА №3 (ВАРИАНТ 2)")
print("=" * 60)

# =============================================================
# Определение функции варианта 2 и её производной:
# f(x) = x^3 - x - 1 = 0, f'(x) = 3*x^2 - 1
# =============================================================

def f(x):
    return x**3 - x - 1.0

def df(x):
    return 3.0 * x**2 - 1.0

# =============================================================
# ЗАДАНИЕ 1: Метод Ньютона
# =============================================================

def newton(f, df, x0, eps=1e-8, max_iter=100):
    x = x0
    history = [x]
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        if abs(dfx) < 1e-15:
            raise ValueError("Производная близка к нулю (метод Ньютона не применим)")
        
        x_new = x - fx / dfx
        history.append(x_new)
        
        if abs(x_new - x) < eps or abs(f(x_new)) < eps:
            return x_new, i + 1, history
        x = x_new
    raise RuntimeError("Метод Ньютона не сошёлся за заданное число итераций")

x0_fixed = 1.5

root_n, iter_n, hist_n = newton(f, df, x0_fixed, eps=1e-8)

print("\n--- Задание 1: Метод Ньютона ---")
print(f"Начальное приближение: x0 = {x0_fixed}")
print(f"Найденный корень: x = {root_n:.10f}")
print(f"Число итераций: {iter_n}")
print(f"Значение f(x) в корне: {f(root_n):.2e}")

# =============================================================
# ЗАДАНИЕ 2: Метод простых итераций (релаксационный вид)
# phi(x) = x - TAU * f(x)
# =============================================================

TAU = 0.15

def phi(x):
    return x - TAU * f(x)

def fixed_point(phi, x0, eps=1e-8, max_iter=2000):
    x = x0
    history = [x]
    for i in range(max_iter):
        x_new = phi(x)
        history.append(x_new)
        
        if not np.isfinite(x_new) or abs(x_new) > 1e10:
            return None, i + 1, history
        if abs(x_new - x) < eps:
            return x_new, i + 1, history
        x = x_new
    return None, max_iter, history

root_fp, iter_fp, hist_fp = fixed_point(phi, x0_fixed, eps=1e-8)

print("\n--- Задание 2: Метод простых итераций ---")
print(f"Параметр релаксации: tau = {TAU}")
print(f"Начальное приближение: x0 = {x0_fixed}")
if root_fp is None:
    print(f"Метод НЕ сошёлся за {iter_fp} итераций")
else:
    print(f"Найденный корень: x = {root_fp:.10f}")
    print(f"Число итераций: {iter_fp}")
    print(f"Значение f(x) в корне: {f(root_fp):.2e}")

# =============================================================
# ЗАДАНИЕ 3: Сравнение методов для различных x0
# =============================================================

print("\n--- Задание 3: Сравнение методов ---")
header = f"{'Метод':<18} {'Нач. прибл.':<12} {'Итераций':<10} {'Корень':<16} {'Невязка':<12}"
print(header)
print("-" * len(header))

test_x0 = [1.0, 1.5, 2.0]

for x0 in test_x0:
    # Метод Ньютона (точность 1e-10)
    try:
        r_n, it_n, _ = newton(f, df, x0, eps=1e-10)
        r_n_str = f"{r_n:.8f}"
        res_n_str = f"{abs(f(r_n)):.2e}"
        it_n_str = str(it_n)
    except Exception:
        r_n_str, it_n_str, res_n_str = "-", "не сошёлся", "-"
    print(f"{'Ньютон':<18} {x0:<12.2f} {it_n_str:<10} {r_n_str:<16} {res_n_str:<12}")

    # Метод простых итераций (точность 1e-10)
    r_f, it_f, _ = fixed_point(phi, x0, eps=1e-10)
    if r_f is None:
        r_f_str, it_f_str, res_f_str = "-", "не сошёлся", "-"
    else:
        r_f_str = f"{r_f:.8f}"
        res_f_str = f"{abs(f(r_f)):.2e}"
        it_f_str = str(it_f)
    print(f"{'Простые итерации':<18} {x0:<12.2f} {it_f_str:<10} {r_f_str:<16} {res_f_str:<12}")

# =============================================================
# ЗАДАНИЕ 4: Визуализация сходимости
# =============================================================

print("\n--- Задание 4: Построение графиков ---")

# График 1: Функция и шаги метода Ньютона
x_vals = np.linspace(0.8, 2.2, 400)
y_vals = f(x_vals)

plt.figure(figsize=(9, 6))
plt.plot(x_vals, y_vals, label=r'$f(x) = x^3 - x - 1$', color='blue', linewidth=2)
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.axvline(root_n, color='red', linestyle='--', alpha=0.7, label=f'Корень x* ≈ {root_n:.4f}')

# Нанесение точек итераций метода Ньютона
plt.plot(hist_n, [f(xi) for xi in hist_n], 'ro-', markersize=6, linewidth=1.2, label='Итерации Ньютона')

plt.title('Метод Ньютона: поиск корня уравнения')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True, alpha=0.6)
plt.tight_layout()
plt.show()

# График 2: Сравнение скорости сходимости
plt.figure(figsize=(9, 5))
plt.plot(range(len(hist_n)), hist_n, 'o-', color='darkred', linewidth=1.5, label='Метод Ньютона')
plt.plot(range(len(hist_fp)), hist_fp, 's--', color='darkblue', linewidth=1.5, label=f'Простые итерации (tau={TAU})')
plt.axhline(root_n, color='green', linestyle=':', linewidth=1.5, label=f'Корень x* = {root_n:.6f}')

plt.title('Сравнение сходимости методов')
plt.xlabel('Номер итерации')
plt.ylabel('Приближение x_n')
plt.legend()
plt.grid(True, alpha=0.6)
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
print("=" * 60)
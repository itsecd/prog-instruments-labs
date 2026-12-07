# Лабораторная работа 1
import math

import matplotlib.pyplot as plt
import numpy as np

print("=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА №1")
print("=" * 60)

# ==================================================
# ЗАДАНИЕ 1: Сравнение точности float64 и float32
# ==================================================


def sinc(x: np.float64 | np.float32) -> float:
    if abs(x) < 1e-300:
        return 1.0
    return float(np.tan(x) / x)


x_vals = np.logspace(-1, -15, 15)

print("\n--- Задание 1: Сравнение float64 и float32 ---")
print(f"{'x':<10} {'float64':<20} {'float32':<20} {'Отн. ошибка':<15}")
print("-" * 65)

for x in x_vals:
    res64 = sinc(np.float64(x))
    res32 = sinc(np.float32(x))
    rel_err = abs(res64 - res32) / abs(res64) if res64 != 0 else 0.0
    print(f"{x:<10.1e} {res64:<20.10f} {res32:<20.10f} {rel_err:<15.2e}")

# ==================================================
# ЗАДАНИЕ 2: Машинный эпсилон
# ==================================================


def machine_epsilon(dtype: type[np.float64] | type[np.float32]) -> float:
    eps = 1.0
    while dtype(1.0 + eps) != dtype(1.0):
        eps /= 2.0
    return eps * 2.0


print("\n--- Задание 2: Машинный эпсилон ---")
print(f"float64: {machine_epsilon(np.float64):.5e}")
print(f"float32: {machine_epsilon(np.float32):.5e}")

# ==================================================
# ЗАДАНИЕ 3: Ряд Тейлора для ln(1-x)
# ==================================================


def my_function(x: float, eps: float = 1e-10) -> tuple[float, int]:
    if abs(x) >= 1:
        raise ValueError(f"|x| = {abs(x)} >= 1")
    term: float = -x
    s: float = term
    n = 2
    while abs(term) > eps:
        term *= x * (n - 1) / n
        s += term
        n += 1
    return s, n - 1


print("\n--- Задание 3: Ряд Тейлора для ln(1-x) ---")

for x in [0.5, 1, 2]:
    for eps in [1e-6, 1e-10]:
        try:
            approx, terms = my_function(x, eps)
            exact = math.log(1 - x)
            print(
                f"x={x:3}, eps={eps:.0e}: approx={approx:.10f}, "
                f"exact={exact:.10f}, terms={terms}, error={abs(approx - exact):.2e}"
            )
        except ValueError:
            print(f"x={x:3}, eps={eps:.0e}: Ряд расходится (|x| >= 1). Область сходимости |x| < 1")

# ==================================================
# ЗАДАНИЕ 4: График погрешности для x=0.5
# ==================================================

print("\n--- Задание 4: График погрешности ---")
x_fixed = 0.5
if abs(x_fixed) >= 1:
    raise ValueError(f"|x| = {abs(x_fixed)} >= 1")
exact_val = math.log(1 - x_fixed)
terms_list: list[int] = []
errors_list: list[float] = []

term: float = -x_fixed
s: float = term
n = 2
while n < 50:
    term *= x_fixed * (n - 1) / n
    s += term
    n += 1
    terms_list.append(n - 1)
    errors_list.append(abs(exact_val - s))

plt.figure(figsize=(8, 5))
plt.semilogy(terms_list, errors_list, "o-", color="red")
plt.title("Погрешность частичных сумм для ln(1-x)")
plt.xlabel("Число членов")
plt.ylabel("Абсолютная погрешность (лог. шкала)")
plt.grid(True, which="both", linestyle="--")
plt.show()

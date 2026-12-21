import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Настройка журнала событий приложения.
LOG_FILE = Path(__file__).with_name("app.log")
LOG_LEVEL = logging.DEBUG


def configure_logging():
    logger = logging.getLogger("numerical_methods")
    logger.setLevel(LOG_LEVEL)
    logger.propagate = False

    # Повторная настройка не должна дублировать записи.
    if not logger.handlers:
        handler = RotatingFileHandler(
            LOG_FILE, maxBytes=1024 * 1024, backupCount=3, encoding="utf-8"
        )
        handler.setLevel(LOG_LEVEL)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | "
            "%(funcName)s:%(lineno)d | %(message)s"
        ))
        logger.addHandler(handler)
    return logger


logger = configure_logging()
logger.info("Numerical methods application started (variant 2)")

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
    logger.info(
        "Newton method started: x0=%g, eps=%g, max_iter=%d",
        x0, eps, max_iter
    )
    x = x0
    history = [x]
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        if abs(dfx) < 1e-15:
            logger.error(
                "Newton method failed: near-zero derivative at x=%g, "
                "df(x)=%g, iteration=%d, x0=%g",
                x, dfx, i + 1, x0
            )
            raise ValueError("Производная близка к нулю (метод Ньютона не применим)")
        
        x_new = x - fx / dfx
        history.append(x_new)
        logger.debug(
            "Newton iteration %d: x0=%g, x=%.12g, f(x)=%.6g, next=%.12g",
            i + 1, x0, x, fx, x_new
        )
        
        if abs(x_new - x) < eps or abs(f(x_new)) < eps:
            logger.info(
                "Newton method converged: x0=%g, root=%.12g, iterations=%d",
                x0, x_new, i + 1
            )
            return x_new, i + 1, history
        x = x_new
    logger.error(
        "Newton method did not converge: x0=%g, max_iter=%d", x0, max_iter
    )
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
    logger.info(
        "Fixed-point method started: x0=%g, eps=%g, max_iter=%d",
        x0, eps, max_iter
    )
    x = x0
    history = [x]
    for i in range(max_iter):
        x_new = phi(x)
        history.append(x_new)
        logger.debug(
            "Fixed-point iteration %d: x0=%g, x=%.12g, next=%.12g",
            i + 1, x0, x, x_new
        )
        
        if not np.isfinite(x_new) or abs(x_new) > 1e10:
            logger.warning(
                "Fixed-point method diverged: x0=%g, iteration=%d, x=%g",
                x0, i + 1, x_new
            )
            return None, i + 1, history
        if abs(x_new - x) < eps:
            logger.info(
                "Fixed-point method converged: x0=%g, root=%.12g, iterations=%d",
                x0, x_new, i + 1
            )
            return x_new, i + 1, history
        x = x_new
    logger.warning(
        "Fixed-point iteration limit reached: x0=%g, max_iter=%d", x0, max_iter
    )
    return None, max_iter, history

logger.info("Relaxation parameter: tau=%g", TAU)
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

logger.info("Method comparison started: initial guesses=%s", test_x0)
for x0 in test_x0:
    logger.info("Comparing methods: x0=%g, eps=%g", x0, 1e-10)
    # Метод Ньютона (точность 1e-10)
    try:
        r_n, it_n, _ = newton(f, df, x0, eps=1e-10)
        r_n_str = f"{r_n:.8f}"
        res_n_str = f"{abs(f(r_n)):.2e}"
        it_n_str = str(it_n)
    except Exception:
        logger.exception("Newton comparison failed: x0=%g", x0)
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
logger.info("Building Newton method root and iteration plot")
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

logger.info("Newton method plot displayed")

# График 2: Сравнение скорости сходимости
logger.info("Building convergence comparison plot")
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

logger.info("Convergence comparison plot displayed")
logger.info("Numerical methods application completed successfully")
print("\n" + "=" * 60)
print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
print("=" * 60)

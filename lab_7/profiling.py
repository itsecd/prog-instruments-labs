import cProfile
import io
import pstats
import time

import numpy as np


def f(x):
    return np.exp(-x**2)


# --- МЕДЛЕННАЯ ВЕРСИЯ (с циклом) ---
def simpson_slow(f, a, b, n):
    if n % 2:
        n += 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    result = f(a) + f(b)
    for i in range(1, n):
        result += (4 if i % 2 == 1 else 2) * f(x[i])
    return h / 3 * result


# --- БЫСТРАЯ ВЕРСИЯ (оптимизированная, векторизованная) ---
def simpson_fast(f, a, b, n):
    if n % 2:
        n += 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)

    # Создаем массив коэффициентов (1, 4, 2, 4, 2, ..., 4, 1)
    coeffs = np.ones(n + 1)
    coeffs[1:-1:2] = 4  # нечетные индексы
    coeffs[2:-1:2] = 2  # четные индексы

    # Умножаем значения функции на коэффициенты и суммируем
    result = np.sum(coeffs * f(x))
    return h / 3 * result


# --- ДЕМОНСТРАЦИЯ ПРОИЗВОДИТЕЛЬНОСТИ ---
if __name__ == "__main__":
    a, b = 0.0, 1.0
    n = 1000000

    print("Запуск медленной версии...")
    start = time.time()
    res_slow = simpson_slow(f, a, b, n)
    time_slow = time.time() - start
    print(f"Результат: {res_slow:.10f}, Время: {time_slow:.4f} сек")

    print("\nЗапуск быстрой версии...")
    start = time.time()
    res_fast = simpson_fast(f, a, b, n)
    time_fast = time.time() - start
    print(f"Результат: {res_fast:.10f}, Время: {time_fast:.4f} сек")

    print(f"\nУскорение: в {time_slow / time_fast:.1f} раз!")

    # --- СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ПРОФИЛИРОВАНИЯ ---
    print("\nСбор профиля медленной версии (cProfile)...")
    pr_slow = cProfile.Profile()
    pr_slow.enable()
    simpson_slow(f, a, b, n)
    pr_slow.disable()

    print("Сбор профиля быстрой версии (cProfile)...")
    pr_fast = cProfile.Profile()
    pr_fast.enable()
    simpson_fast(f, a, b, n)
    pr_fast.disable()

    # Сохраняем оба отчета в один файл
    with open("profiling_report.txt", "w", encoding="utf-8") as f_out:
        f_out.write("=" * 60 + "\n")
        f_out.write("ПРОФИЛИРОВАНИЕ МЕДЛЕННОЙ ВЕРСИИ (simpson_slow)\n")
        f_out.write("=" * 60 + "\n")
        s_slow = io.StringIO()
        ps_slow = pstats.Stats(pr_slow, stream=s_slow).sort_stats('cumulative')
        ps_slow.print_stats(10)
        f_out.write(s_slow.getvalue())

        f_out.write("\n\n")
        f_out.write("=" * 60 + "\n")
        f_out.write("ПРОФИЛИРОВАНИЕ БЫСТРОЙ ВЕРСИИ (simpson_fast)\n")
        f_out.write("=" * 60 + "\n")
        s_fast = io.StringIO()
        ps_fast = pstats.Stats(pr_fast, stream=s_fast).sort_stats('cumulative')
        ps_fast.print_stats(10)
        f_out.write(s_fast.getvalue())

    print("Отчет профилирования сохранен в файл profiling_report.txt")
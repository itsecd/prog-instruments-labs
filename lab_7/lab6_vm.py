import numpy as np
import matplotlib.pyplot as plt


def f(x):
    """f(x) = 1 / (1 + x^2); для массивов - без лишних временных буферов."""
    if isinstance(x, np.ndarray) and x.ndim:
        buf = np.square(x, dtype=np.float64)
        buf += 1.0
        np.reciprocal(buf, out=buf)
        return buf
    return 1.0 / (1.0 + x * x)


def df_analytical(x):
    return -2.0 * x / ((1.0 + x**2)**2)


def left_diff(f, x, h):
    return (f(x) - f(x - h)) / h


def right_diff(f, x, h):
    return (f(x + h) - f(x)) / h


def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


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
    x = np.linspace(a + h / 2, b - h / 2, n)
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
    fx = f(x)
    # нечётные узлы -> вес 4, чётные -> вес 2: срезы вместо цикла
    return h / 3 * (fx[0] + fx[-1] + 4.0 * np.sum(fx[1:-1:2])
                    + 2.0 * np.sum(fx[2:-1:2]))


def main():
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №6 - ВАРИАНТ 16")
    print("=" * 60)

    # --- ЗАДАНИЕ 1 и 2: Численное дифференцирование ---
    x0 = 1.0
    h_values = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    print("\n--- Задание 1 и 2: Численное дифференцирование ---")
    print(f"x0 = {x0}, точное значение f'(x0) = {df_analytical(x0):.8f}")
    print(f"{'h':<10} {'Левая':<15} {'Правая':<15} "
          f"{'Центральная':<15} {'Ошибка центр.':<15}")
    print("-" * 75)
    errors_central = []
    for h in h_values:
        dl = left_diff(f, x0, h)
        dr = right_diff(f, x0, h)
        dc = central_diff(f, x0, h)
        err_c = abs(dc - df_analytical(x0))
        errors_central.append(err_c)
        print(f"{h:<10.0e} {dl:<15.8f} {dr:<15.8f} "
              f"{dc:<15.8f} {err_c:<15.2e}")

    # График ошибки центральной разности
    plt.figure(figsize=(8, 5))
    plt.loglog(h_values, errors_central, 'o-', color='red', linewidth=2)
    plt.title('Зависимость абсолютной ошибки центральной разности от шага h')
    plt.xlabel('Шаг h (лог. шкала)')
    plt.ylabel('Абсолютная ошибка (лог. шкала)')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.show()

    # --- ЗАДАНИЕ 3 и 4: Численное интегрирование ---
    print("\n--- Задание 3 и 4: Численное интегрирование ---")
    a, b = 0.0, 2.0
    # Точный интеграл от 1/(1+x^2) на [0,2] равен arctg(2)
    exact_integral = np.arctan(2.0)
    print(f"Интеграл f(x) от {a} до {b}. "
          f"Точное значение: {exact_integral:.8f}")

    n_values = [2, 4, 8, 16, 32, 64]
    print(f"\n{'n':<6} {'Лев.пр.':<12} {'Прав.пр.':<12} "
          f"{'Сред.пр.':<12} {'Трапеции':<12} {'Симпсон':<12}")
    print("-" * 75)
    results = {}
    for n in n_values:
        il = rectangle_left(f, a, b, n)
        ir = rectangle_right(f, a, b, n)
        im = rectangle_mid(f, a, b, n)
        it = trapezoidal(f, a, b, n)
        isim = simpson(f, a, b, n)
        results[n] = (il, ir, im, it, isim)
        print(f"{n:<6} {il:<12.8f} {ir:<12.8f} {im:<12.8f} "
              f"{it:<12.8f} {isim:<12.8f}")

    # Ошибки и график
    print("\n--- Ошибки методов интегрирования ---")
    print(f"{'n':<6} {'Лев.пр.':<15} {'Прав.пр.':<15} "
          f"{'Сред.пр.':<15} {'Трапеции':<15} {'Симпсон':<15}")
    print("-" * 85)
    errors_left, errors_right, errors_mid = [], [], []
    errors_trap, errors_simp = [], []
    for n in n_values:
        il, ir, im, it, isim = results[n]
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
        print(f"{n:<6} {el:<15.2e} {er:<15.2e} {em:<15.2e} "
              f"{et:<15.2e} {es:<15.2e}")

    plt.figure(figsize=(9, 6))
    plt.loglog(n_values, errors_left, 'o-', label='Левые прямоугольники')
    plt.loglog(n_values, errors_right, 's-', label='Правые прямоугольники')
    plt.loglog(n_values, errors_mid, 'd-', label='Средние прямоугольники')
    plt.loglog(n_values, errors_trap, '^-', label='Трапеции')
    plt.loglog(n_values, errors_simp, '*-', label='Симпсон', linewidth=2)
    plt.title('Сравнение погрешностей методов интегрирования')
    plt.xlabel('Количество интервалов n (лог. шкала)')
    plt.ylabel('Абсолютная ошибка (лог. шкала)')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.show()

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    main()

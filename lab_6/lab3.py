import numpy as np
import matplotlib.pyplot as plt


# =========================================
# Функция и производная (ВАРИАНТ 8)
# f(x) = x - ln(x) - 2
# =========================================
def f(x):
    return x - np.log(x) - 2


def df(x):
    return 1 - 1 / x


# =========================================
# Задание 1: Метод Ньютона
# =========================================
def newton(f, df, x0, eps=1e-8, max_iter=100):
    """
    Метод Ньютона.
    x0 - начальное приближение,
    eps - точность,
    max_iter - максимальное число итераций.
    Возвращает (корень, число итераций, список приближений).
    """
    x = x0
    history = [x]

    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)

        if abs(dfx) < 1e-15:
            raise ValueError("Производная равна нулю (метод Ньютона не применим)")

        x_new = x - fx / dfx
        history.append(x_new)

        if abs(x_new - x) < eps or abs(f(x_new)) < eps:
            return x_new, i + 1, history

        x = x_new

    raise RuntimeError("Метод Ньютона не сошелся за заданное число итераций")


# =========================================
# Задание 2: Метод простых итераций
# =========================================
TAU = 0.05


def phi(x):
    return x - TAU * f(x)


def fixed_point(phi, x0, eps=1e-8, max_iter=2000):
    """
    Метод простых итераций.
    Возвращает (корень, число итераций, список приближений) или
    (None, число итераций, history), если метод не сошелся.
    """
    x = x0
    history = [x]

    for i in range(max_iter):
        x_new = phi(x)
        history.append(x_new)

        # защита от расходимости и переполнения
        if not np.isfinite(x_new) or abs(x_new) > 1e10:
            return None, i + 1, history

        if abs(x_new - x) < eps:
            return x_new, i + 1, history

        x = x_new

    return None, max_iter, history


def main():
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №3 ВАРИАНТ 8")
    print("=" * 60)

    # =========================================
    # Задание 1: Метод Ньютона
    # =========================================
    x0 = 3.0
    root, iterations, hist = newton(f, df, x0)

    print("\n--- Задание 1: Метод Ньютона ---")
    print(f"Начальное приближение: x0 = {x0}")
    print(f"Найденный корень: x = {root:.10f}")
    print(f"Число итераций: {iterations}")
    print(f"Значение f(x) в корне: {f(root):.2e}")

    # =========================================
    # Задание 2: Метод простых итераций
    # =========================================
    x0_fixed = 3.0
    root_fixed, iter_fixed, hist_fixed = fixed_point(phi, x0_fixed)

    print("\n--- Задание 2: Метод простых итераций ---")
    print(f"Параметр релаксации: tau = {TAU}")
    print(f"Начальное приближение: x0 = {x0_fixed}")

    if root_fixed is None:
        print(f"Метод НЕ сошелся за {iter_fixed} итераций")
        print(f"Последнее приближение: x ~ {hist_fixed[-1]:.6e}")
    else:
        print(f"Найденный корень: x = {root_fixed:.10f}")
        print(f"Число итераций: {iter_fixed}")
        print(f"Значение f(x) в корне: {f(root_fixed):.2e}")

    # =========================================
    # Задание 3: Сравнение методов
    # =========================================
    print("\n--- Задание 3: Сравнение методов ---")
    print(
        f'{"Метод":<20} {"Нач. приб.":<12} '
        f'{"Итераций":<10} {"Корень":<15} {"Невязка":<15}'
    )
    print("-" * 80)

    # Берем точки x0 - 0.5, x0, x0 + 0.5
    for x0 in [2.5, 3.0, 3.5]:
        # Метод Ньютона
        try:
            root_n, it_n, _ = newton(f, df, x0, eps=1e-10)
            root_n_str = f"{root_n:.8f}"
            res_n_str = f"{f(root_n):.2e}"
            it_n_str = str(it_n)
        except Exception:
            root_n_str = "Не сошелся"
            it_n_str = "-"
            res_n_str = "-"

        # Метод простых итераций
        root_f, it_f, _ = fixed_point(phi, x0, eps=1e-10)

        if root_f is None:
            root_f_str = "Не сошелся"
            res_f_str = "-"
            it_f_str = str(it_f)
        else:
            root_f_str = f"{root_f:.8f}"
            res_f_str = f"{f(root_f):.2e}"
            it_f_str = str(it_f)

        print(
            f'{"Ньютон":<20} {x0:<12.2f} '
            f'{it_n_str:<10} {root_n_str:<15} {res_n_str:<15}'
        )
        print(
            f'{"Простые итерации":<20} {x0:<12.2f} '
            f'{it_f_str:<10} {root_f_str:<15} {res_f_str:<15}'
        )

    # =========================================
    # Задание 4: Визуализация сходимости
    # =========================================
    print("\n--- Задание 4: График сходимости ---")

    # Для ln(x) берем x > 0, иначе будет ошибка
    x_vals = np.linspace(0.1, 5, 400)
    y_vals = f(x_vals)

    # Первый график: сама функция и точки итераций Ньютона
    plt.figure(figsize=(9, 6))
    plt.plot(x_vals, y_vals, label="f(x) = x - ln(x) - 2", linewidth=2)
    plt.axhline(0, color="black", linestyle="-", linewidth=0.8)
    plt.axvline(
        root,
        color="red",
        linestyle="--",
        linewidth=1,
        label=f"Корень x = {root:.4f}"
    )

    # Итерации Ньютона на графике функции
    plt.plot(
        hist,
        [f(xi) for xi in hist],
        "ro-",
        markersize=6,
        linewidth=1.2,
        label="Итерации Ньютона"
    )

    plt.title("Метод Ньютона: поиск корня уравнения")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True, alpha=0.6)
    plt.tight_layout()
    plt.show()

    # =========================================
    # Второй график: Сравнение сходимости x_n -> x*
    # =========================================
    plt.figure(figsize=(9, 5))

    # --- ИЗМЕНЕНИЕ: Искусственно продлеваем историю Ньютона ---
    # Берем длину истории простых итераций как эталон
    max_len = len(hist_fixed)
    hist_extended = list(hist)  # копируем оригинальный список

    # Пока длина меньше нужной, добавляем последнее значение (корень)
    while len(hist_extended) < max_len:
        hist_extended.append(hist[-1])
        # ----------------------------------------------------------

    # Рисуем ИСПОЛЬЗУЯ hist_extended (продленную историю)
    plt.plot(
        range(len(hist_extended)),  # изменили
        hist_extended,  # изменили
        "o-",
        color="darkred",
        linewidth=1.5,
        label="Метод Ньютона"
    )
    plt.plot(
        range(len(hist_fixed)),
        hist_fixed,
        "s-",
        color="darkblue",
        linewidth=1.5,
        label=f"Простые итерации (tau={TAU})"
    )
    plt.axhline(
        root,
        color="green",
        linestyle=":",
        linewidth=1.5,
        label=f"Корень x* = {root:.6f}"
    )

    plt.title("Сравнение сходимости методов")
    plt.xlabel("Номер итерации")
    plt.ylabel("Приближение x_n")
    plt.legend()
    plt.grid(True, alpha=0.6)
    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    main()
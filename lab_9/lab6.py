"""Численное дифференцирование и интегрирование с YAML-конфигами."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from omegaconf import OmegaConf

from config_loader import load_config


def f(x):
    return np.cos(x)

def df_analytical(x):
    return -np.sin(x)


def left_diff(f, x, h):
    return (f(x) - f(x - h)) / h

def right_diff(f, x, h):
    return (f(x + h) - f(x)) / h

def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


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


def finish_plot(plt, settings, filename):
    """Показать график или сохранить его согласно настройкам."""
    if settings.save:
        output = Path(settings.output_dir)
        if not output.is_absolute():
            output = Path(__file__).resolve().parent / output
        output.mkdir(parents=True, exist_ok=True)
        path = output / filename
        plt.savefig(path, dpi=settings.dpi)
        print(f"График сохранён: {path}")
    if settings.show:
        plt.show()
    plt.close()


def run(cfg):
    """Выполнить вычисления со значениями из объединённого конфига."""
    if not cfg.plot.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0 = cfg.differentiation.point
    h_values = list(cfg.differentiation.steps)
    a = cfg.integration.lower
    b = cfg.integration.upper
    n_values = list(cfg.integration.subdivisions)
    exact_integral = np.sin(b) - np.sin(a)

    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №6 (ВАРИАНТ 2)")
    print("=" * 60)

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

    print("\n--- Задание 2: График погрешности дифференцирования ---")

    plt.figure(figsize=tuple(cfg.plot.differentiation_size))
    plt.loglog(h_values, errors_central, 'o-', color='red', linewidth=2, label='Центральная разность')
    plt.title('Зависимость погрешности центральной разности от шага h')
    plt.xlabel('Шаг h')
    plt.ylabel('Абсолютная погрешность')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    finish_plot(plt, cfg.plot, "differentiation.png")

    print("\n--- Задание 3: Численное интегрирование ---")
    b_label = "pi/2" if b == np.pi / 2 else f"{b:g}"
    print(f"Интеграл cos(x) от {a} до {b_label} (точное: {exact_integral:.8f})")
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

    plt.figure(figsize=tuple(cfg.plot.integration_size))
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
    finish_plot(plt, cfg.plot, "integration.png")

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env", choices=("base", "dev", "prod"), default="prod"
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="Переопределение параметра конфига; можно указать несколько раз"
    )
    parser.add_argument(
        "--show-config", action="store_true", help="Вывести итоговый YAML"
    )
    args = parser.parse_args()
    try:
        cfg = load_config(args.env, args.set)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.show_config:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    run(cfg)


if __name__ == "__main__":
    main()

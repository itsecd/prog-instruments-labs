"""Сравнение методов решения уравнения x³ + x − 1 = 0."""

import logging
from logging.handlers import RotatingFileHandler

from methods import TAU, df, f, fixed_point, newton, phi
from plots import plot_convergence, plot_newton

logger = logging.getLogger("solver")
START = 0.5
COMPARISON_STARTS = (0.0, START, 1.0)
COMPARISON_EPS = 1e-10


def configure_logging() -> None:
    """Подробный журнал в файле, предупреждения и ошибки в stderr."""
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    logger.addHandler(console)

    log_file = RotatingFileHandler(
        "solver.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    log_file.setLevel(logging.DEBUG)
    log_file.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    logger.addHandler(log_file)


def print_result(root: float | None, iterations: int, history: list[float]) -> None:
    print(f"Начальное приближение: x0 = {history[0]}")
    if root is None:
        print(f"Метод НЕ сошёлся за {iterations} итераций")
        print(f"Последнее приближение: x ~ {history[-1]:.6e}")
        return
    print(f"Найденный корень: x = {root:.10f}")
    print(f"Число итераций: {iterations}")
    print(f"Значение f(x) в корне: {f(root):.2e}")


def print_row(method: str, start: float, root: float | None, iterations: int | None) -> None:
    steps = str(iterations) if iterations is not None else "-"
    value = f"{root:.8f}" if root is not None else "не сошёлся"
    residual = f"{f(root):.2e}" if root is not None else "-"
    print(f"{method:<20} {start:<12.2f} {steps:<10} {value:<15} {residual:<12}")


def compare_methods() -> None:
    logger.info("Сравнение методов для x0=%s, eps=%g", COMPARISON_STARTS, COMPARISON_EPS)
    print("\n--- Задание 3: Сравнение методов ---")
    print(f"{'Метод':<20} {'Нач. прибл.':<12} {'Итераций':<10} {'Корень':<15} {'Невязка':<12}")
    print("-" * 70)
    for start in COMPARISON_STARTS:
        try:
            root, steps, _ = newton(f, df, start, eps=COMPARISON_EPS)
        except (ValueError, RuntimeError) as error:
            logger.warning("Метод Ньютона пропущен при x0=%g. %s", start, error)
            print_row("Ньютон", start, None, None)
        else:
            print_row("Ньютон", start, root, steps)

        fixed_root, steps, _ = fixed_point(phi, start, eps=COMPARISON_EPS)
        print_row("Простые итерации", start, fixed_root, steps)


def print_errors(root: float, newton_history: list[float], fixed_history: list[float]) -> None:
    print("\nПогрешности |x_n - x*|:")
    print("Ньютон:", [f"{abs(x - root):.2e}" for x in newton_history])
    print("Простые итерации (первые 12):", [f"{abs(x - root):.2e}" for x in fixed_history[:12]])


def main() -> None:
    logger.info("Начало расчёта, x0=%g, tau=%g", START, TAU)
    print("=" * 60)
    print(f"ЛАБОРАТОРНАЯ РАБОТА №3. Вариант 13: x^3 + x - 1 = 0, x0 = {START}")
    print("=" * 60)

    root, steps, history = newton(f, df, START)
    print("\n--- Задание 1: Метод Ньютона ---")
    print_result(root, steps, history)

    fixed_root, fixed_steps, fixed_history = fixed_point(phi, START)
    print("\n--- Задание 2: Метод простых итераций ---")
    print(f"Параметр релаксации: tau = {TAU}")
    print(f"Коэффициент сходимости q = |phi'(x*)| = {abs(1 - TAU * df(root)):.4f}")
    print_result(fixed_root, fixed_steps, fixed_history)

    compare_methods()
    print("\n--- Задание 4: График сходимости ---")
    plot_newton(root, history)
    plot_convergence(root, history, fixed_history)

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)
    print_errors(root, history, fixed_history)
    logger.info("Расчёт завершён")


if __name__ == "__main__":
    try:
        configure_logging()
        main()
    except Exception:
        logger.exception("Не удалось завершить расчёт")
        raise SystemExit(1) from None

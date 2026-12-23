"""Уравнение варианта 13 и методы поиска корня."""

from collections.abc import Callable
from math import isfinite

TAU = 0.3
MIN_DERIVATIVE = 1e-15
DIVERGENCE_LIMIT = 1e10


def f(x: float) -> float:
    return x**3 + x - 1


def df(x: float) -> float:
    return 3 * x**2 + 1


def newton(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    eps: float = 1e-8,
    max_iter: int = 100,
) -> tuple[float, int, list[float]]:
    """Метод Ньютона. Возвращает (корень, число итераций, список приближений)."""
    x = x0
    history = [x]
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        if abs(dfx) < MIN_DERIVATIVE:
            raise ValueError("Производная равна нулю (метод Ньютона не применим)")
        x_new = x - fx / dfx
        history.append(x_new)
        if abs(x_new - x) < eps or abs(f(x_new)) < eps:
            return x_new, i + 1, history
        x = x_new
    raise RuntimeError("Метод Ньютона не сошёлся за заданное число итераций")


def phi(x: float) -> float:
    return x - TAU * f(x)


def fixed_point(
    phi: Callable[[float], float], x0: float, eps: float = 1e-8, max_iter: int = 2000
) -> tuple[float | None, int, list[float]]:
    """Метод простых итераций. Возвращает (корень | None, итерации, history)."""
    x = x0
    history = [x]
    for i in range(max_iter):
        x_new = phi(x)
        history.append(x_new)
        if not isfinite(x_new) or abs(x_new) > DIVERGENCE_LIMIT:
            return None, i + 1, history
        if abs(x_new - x) < eps:
            return x_new, i + 1, history
        x = x_new
    return None, max_iter, history

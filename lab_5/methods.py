"""Уравнение варианта 13 и методы поиска корня."""

import logging
from collections.abc import Callable
from math import isfinite

logger = logging.getLogger("solver.methods")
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
        logger.debug("Ньютон, шаг %d, x=%.12g", i + 1, x_new)
        if abs(x_new - x) < eps or abs(f(x_new)) < eps:
            logger.info("Ньютон, x0=%g, корень=%.12g, итераций=%d", x0, x_new, i + 1)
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
        logger.debug("Простые итерации, шаг %d, x=%.12g", i + 1, x_new)
        if not isfinite(x_new) or abs(x_new) > DIVERGENCE_LIMIT:
            logger.warning("Расходимость при x0=%g на шаге %d, x=%g", x0, i + 1, x_new)
            return None, i + 1, history
        if abs(x_new - x) < eps:
            logger.info("Простые итерации, x0=%g, корень=%.12g, итераций=%d", x0, x_new, i + 1)
            return x_new, i + 1, history
        x = x_new
    logger.warning("Достигнут лимит в %d итераций при x0=%g, eps=%g", max_iter, x0, eps)
    return None, max_iter, history

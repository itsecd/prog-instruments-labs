"""Построение графиков без открытия графического окна."""

import logging

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from methods import TAU, f

logger = logging.getLogger("solver.plots")


def save_plot(figure: Figure, ax: Axes, filename: str) -> None:
    ax.legend()
    ax.grid(True, alpha=0.6)
    figure.savefig(filename, dpi=150, bbox_inches="tight")
    logger.info("Сохранён график %s", filename)


def plot_newton(root: float, history: list[float]) -> None:
    x_vals = np.linspace(0, 1.2, 400)
    y_vals = [f(float(x)) for x in x_vals]

    figure = Figure(figsize=(9, 6))
    ax = figure.subplots()
    ax.plot(x_vals, y_vals, label="f(x) = x^3 + x - 1", linewidth=2)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.axvline(root, color="red", linestyle="--", label=f"Корень x = {root:.4f}")
    ax.plot(
        history,
        [f(xi) for xi in history],
        "ro-",
        markersize=6,
        linewidth=1.2,
        label="Итерации Ньютона",
    )
    ax.set_title("Метод Ньютона: поиск корня уравнения")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    save_plot(figure, ax, "fig1_newton.png")


def plot_convergence(root: float, newton_history: list[float], fixed_history: list[float]) -> None:
    figure = Figure(figsize=(9, 5))
    ax = figure.subplots()
    ax.plot(
        range(len(newton_history)),
        newton_history,
        "o-",
        color="darkred",
        linewidth=1.5,
        label="Метод Ньютона",
    )
    ax.plot(
        range(len(fixed_history)),
        fixed_history,
        "s--",
        color="darkblue",
        linewidth=1.5,
        label=f"Простые итерации (tau={TAU})",
    )
    ax.axhline(root, color="green", linestyle=":", linewidth=1.5, label=f"Корень x* = {root:.6f}")
    ax.set_title("Сравнение сходимости методов")
    ax.set_xlabel("Номер итерации")
    ax.set_ylabel("Приближение x_n")
    save_plot(figure, ax, "fig2_convergence.png")

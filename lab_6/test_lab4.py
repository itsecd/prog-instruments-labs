"""Тесты многомерного метода Ньютона и демонстрации решения."""

import builtins
import runpy

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from lab_6 import lab4


@pytest.fixture
def initial_point():
    """Вариантное начальное приближение."""
    return np.array([0.8, 0.5])


@pytest.fixture
def positive_root():
    """Точное решение системы в первом квадранте."""
    return np.full(2, 1 / np.sqrt(2))


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ([0, 0], [-1, 0]),
        ([1, 0], [0, 1]),
        ([1, 2], [4, -3]),
    ],
)
def test_system_values(point, expected):
    np.testing.assert_allclose(lab4.F(np.array(point)), expected)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ([0, 0], [[0, 0], [0, 0]]),
        ([1, 2], [[2, 4], [2, -4]]),
        ([-1, -2], [[-2, -4], [-2, 4]]),
    ],
)
def test_jacobian_values(point, expected):
    np.testing.assert_allclose(lab4.J(np.array(point)), expected)


@pytest.mark.parametrize(
    ("start", "signs"),
    [
        ([0.8, 0.5], [1, 1]),
        ([-0.8, 0.5], [-1, 1]),
        ([-0.8, -0.5], [-1, -1]),
        ([0.8, -0.5], [1, -1]),
        ([1.5, 1.5], [1, 1]),
        ([0.1, 0.9], [1, 1]),
    ],
)
def test_newton_converges_from_different_points(start, signs):
    root, _, _ = lab4.newton_system(lab4.F, lab4.J, np.array(start))
    expected = np.array(signs) / np.sqrt(2)
    np.testing.assert_allclose(root, expected, atol=1e-8, rtol=0)


def test_newton_residual(initial_point):
    root, _, _ = lab4.newton_system(lab4.F, lab4.J, initial_point)
    assert np.linalg.norm(lab4.F(root)) < 1e-8


def test_newton_does_not_change_input(initial_point):
    original = initial_point.copy()
    lab4.newton_system(lab4.F, lab4.J, initial_point)
    np.testing.assert_array_equal(initial_point, original)


def test_iteration_history(initial_point):
    root, count, history = lab4.newton_system(
        lab4.F, lab4.J, initial_point
    )
    assert len(history) == count + 1
    np.testing.assert_array_equal(history[0], initial_point)
    np.testing.assert_array_equal(history[-1], root)
    assert not np.shares_memory(history[0], history[-1])


def test_already_converged(positive_root):
    root, count, history = lab4.newton_system(
        lab4.F, lab4.J, positive_root
    )
    assert count == 0
    assert len(history) == 1
    np.testing.assert_array_equal(root, positive_root)


@pytest.mark.parametrize("start", [[0, 0], [1, 0], [0, 1]])
def test_singular_jacobian(start):
    with pytest.raises(ValueError, match="Матрица Якоби вырождена"):
        lab4.newton_system(lab4.F, lab4.J, np.array(start))


def test_iteration_limit(initial_point):
    with pytest.raises(RuntimeError, match="не сошёлся"):
        lab4.newton_system(
            lab4.F, lab4.J, initial_point, eps=1e-12, max_iter=1
        )


def test_newton_with_stub_functions():
    """Стабы F/J изолируют алгоритм от исходной системы."""
    target = np.array([2.0, -3.0])
    jacobian_calls = []

    def linear_function(point):
        return point - target

    def identity_jacobian(point):
        jacobian_calls.append(point.copy())
        return np.eye(2)

    root, count, _ = lab4.newton_system(
        linear_function, identity_jacobian, np.zeros(2)
    )
    np.testing.assert_array_equal(root, target)
    assert count == 1
    assert len(jacobian_calls) == 1
    np.testing.assert_array_equal(jacobian_calls[0], np.zeros(2))


def test_small_step_stopping_condition():
    """Заглушки моделируют ненулевую невязку, но очень малый шаг."""
    root, count, history = lab4.newton_system(
        lambda point: np.ones(2),
        lambda point: np.eye(2) * 1e12,
        np.zeros(2),
    )
    assert count == 1
    assert len(history) == 2
    np.testing.assert_allclose(root, [-1e-12, -1e-12], rtol=1e-12, atol=0)


@pytest.fixture
def shown_plots(monkeypatch):
    """Перехватываем plt.show без открытия окон."""
    plots = []

    def fake_show():
        plots.append(plt.gca())

    monkeypatch.setattr(plt, "show", fake_show)
    yield plots
    plt.close("all")


def test_demo_output_and_plot(shown_plots, capsys, positive_root):
    """Проверяем вывод и данные графика при обычном запуске."""
    runpy.run_path(lab4.__file__, run_name="__main__")
    output = capsys.readouterr().out

    for number in range(1, 5):
        assert f"Задание {number}:" in output
    assert "Решение scipy:" in output
    assert "ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ" in output

    assert len(shown_plots) == 1
    axes = shown_plots[0]
    assert len(axes.lines) == 3
    assert axes.get_xlabel() == "x"
    assert axes.get_ylabel() == "y"
    root_line = axes.lines[1]
    np.testing.assert_allclose(
        [root_line.get_xdata()[0], root_line.get_ydata()[0]],
        positive_root,
        atol=1e-8,
    )


def test_demo_handles_missing_scipy_and_failed_start(
    monkeypatch, capsys, shown_plots
):
    """Имитируем отсутствие SciPy и сбой одной начальной точки."""
    original_import = builtins.__import__
    original_solver = lab4.newton_system

    def import_without_scipy(name, *args, **kwargs):
        if name == "scipy.optimize":
            raise ImportError("SciPy unavailable for this test")
        return original_import(name, *args, **kwargs)

    def solver_with_failed_start(function, jacobian, point, **kwargs):
        if np.array_equal(point, [-0.8, 0.5]):
            raise RuntimeError("Simulated non-convergence")
        return original_solver(function, jacobian, point, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_scipy)
    monkeypatch.setattr(lab4, "newton_system", solver_with_failed_start)

    lab4.main()
    output = capsys.readouterr().out
    assert "scipy не установлен. Пропускаем." in output
    assert "не сошёлся" in output
    assert "ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ" in output
    assert len(shown_plots) == 1

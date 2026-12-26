"""Юнит-тесты для lab3.py (метод Ньютона и метод простых итераций)."""

import runpy
from unittest.mock import Mock, call

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import lab3


class PlotSpy:
    """Заглушка вместо matplotlib.pyplot: запоминает вызовы и ничего не рисует."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def method(*args, **kwargs):
            self.calls.append((name, args, kwargs))

        return method

    def names(self):
        return [name for name, _, _ in self.calls]


#  исходные функции


def test_f_known_values_and_numpy_array():
    x = np.array([1.0, np.e])

    assert np.allclose(lab3.f(x), [-1.0, np.e - 3.0])


@pytest.mark.parametrize(
    "x, expected",
    [
        (0.5, -1.0),
        (1.0, 0.0),
        (2.0, 0.5),
        (4.0, 0.75),
    ],
)
def test_df_known_values(x, expected):
    assert lab3.df(x) == pytest.approx(expected)


def test_phi_uses_relaxation_parameter():
    expected = 3.0 - lab3.TAU * (1.0 - np.log(3.0))

    assert lab3.phi(3.0) == pytest.approx(expected)


#  метод Ньютона


@pytest.mark.parametrize("x0", [2.5, 3.0, 3.5])
def test_newton_finds_root_for_different_initial_values(x0):
    root, iterations, history = lab3.newton(lab3.f, lab3.df, x0, eps=1e-10)

    assert root == pytest.approx(3.1461932206205825, abs=1e-8)
    assert abs(lab3.f(root)) < 1e-9
    assert iterations > 0
    assert history[0] == x0
    assert history[-1] == root
    assert len(history) == iterations + 1


def test_newton_solves_simple_quadratic_equation():
    root, iterations, history = lab3.newton(
        lambda x: x**2 - 4,
        lambda x: 2 * x,
        x0=1.0,
    )

    assert root == pytest.approx(2.0)
    assert iterations == len(history) - 1
    assert history[:3] == [1.0, 2.5, 2.05]
    assert history[-1] == pytest.approx(2.0)


def test_newton_raises_on_zero_derivative():
    with pytest.raises(ValueError, match="Производная равна нулю"):
        lab3.newton(lab3.f, lab3.df, x0=1.0)


def test_newton_raises_when_iteration_limit_is_exhausted():
    with pytest.raises(RuntimeError, match="не сошелся"):
        lab3.newton(
            lambda x: 10.0,
            lambda x: 1.0,
            x0=0.0,
            max_iter=2,
        )


def test_newton_uses_supplied_functions_with_mocks():
    """Моки изолируют алгоритм от вычислений и позволяют проверить вызовы."""
    function = Mock(side_effect=lambda x: x - 2.0)
    derivative = Mock(return_value=1.0)

    root, iterations, history = lab3.newton(function, derivative, x0=0.0)

    assert root == 2.0
    assert iterations == 1
    assert history == [0.0, 2.0]
    assert function.call_args_list == [call(0.0), call(2.0)]
    derivative.assert_called_once_with(0.0)


#  метод простых итераций


def test_fixed_point_finds_root_of_variant_function():
    root, iterations, history = lab3.fixed_point(lab3.phi, x0=3.0, eps=1e-9)

    assert root == pytest.approx(3.1461932206205825, abs=1e-7)
    assert abs(lab3.f(root)) < 1e-7
    assert history[0] == 3.0
    assert history[-1] == root
    assert len(history) == iterations + 1


def test_fixed_point_converges_for_contracting_function():
    root, iterations, history = lab3.fixed_point(
        lambda x: 0.5 * x + 1.0,
        x0=0.0,
    )

    assert root == pytest.approx(2.0)
    assert iterations > 1
    assert history[0] == 0.0
    assert history[-1] == root


@pytest.mark.parametrize("next_value", [np.inf, -np.inf, np.nan, 1e11, -1e11])
def test_fixed_point_stops_on_divergence(next_value):
    iteration_function = Mock(return_value=next_value)

    root, iterations, history = lab3.fixed_point(iteration_function, x0=2.0)

    assert root is None
    assert iterations == 1
    assert history[0] == 2.0
    assert len(history) == 2
    iteration_function.assert_called_once_with(2.0)


def test_fixed_point_returns_none_when_iteration_limit_is_exhausted():
    root, iterations, history = lab3.fixed_point(
        lambda x: x + 1.0,
        x0=0.0,
        max_iter=3,
    )

    assert root is None
    assert iterations == 3
    assert history == [0.0, 1.0, 2.0, 3.0]


def test_fixed_point_calls_iteration_function_with_mock():
    """Мок фиксирует каждое обращение алгоритма к итерационной функции."""
    iteration_function = Mock(side_effect=lambda x: 0.5 * x + 1.0)

    root, iterations, history = lab3.fixed_point(iteration_function, x0=0.0)

    assert root == pytest.approx(2.0)
    assert iteration_function.call_count == iterations
    assert iteration_function.call_args_list[0] == call(0.0)
    assert iteration_function.call_args_list[-1] == call(history[-2])


#  запуск main


def test_main_prints_results_and_builds_two_plots(monkeypatch, capsys):
    """Графики заменяются шпионом, поэтому тест не открывает окон."""
    spy = PlotSpy()
    monkeypatch.setattr(lab3, "plt", spy)

    lab3.main()

    out = capsys.readouterr().out
    assert "ЛАБОРАТОРНАЯ РАБОТА №3 ВАРИАНТ 8" in out
    assert "Задание 1: Метод Ньютона" in out
    assert "Задание 2: Метод простых итераций" in out
    assert "Задание 3: Сравнение методов" in out
    assert "ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ" in out
    assert spy.names().count("figure") == 2
    assert spy.names().count("show") == 2
    assert spy.names()[-1] == "show"


def test_main_handles_newton_error_and_fixed_point_divergence(monkeypatch, capsys):
    """Стабы направляют main по веткам ошибки и отсутствия сходимости."""
    calls = {"newton": 0, "fixed_point": 0}

    def newton_stub(f, df, x0, eps=1e-8, max_iter=100):
        calls["newton"] += 1
        if calls["newton"] == 1:
            return 3.0, 1, [3.0, 3.1]
        raise RuntimeError("Тестовая ошибка сходимости")

    def fixed_point_stub(phi, x0, eps=1e-8, max_iter=2000):
        calls["fixed_point"] += 1
        return None, 2, [x0, np.inf]

    monkeypatch.setattr(lab3, "newton", newton_stub)
    monkeypatch.setattr(lab3, "fixed_point", fixed_point_stub)
    monkeypatch.setattr(lab3, "plt", PlotSpy())

    lab3.main()

    out = capsys.readouterr().out
    assert "Не сошелся" in out
    assert "Метод НЕ сошелся за 2 итераций" in out
    assert calls == {"newton": 4, "fixed_point": 4}


#  запуск файла целиком


def test_importing_module_has_no_side_effects(capsys):
    runpy.run_path(lab3.__file__, run_name="lab3_imported")

    assert capsys.readouterr().out == ""


def test_running_as_script_executes_main(monkeypatch, capsys):
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda *args, **kwargs: None)

    runpy.run_path(lab3.__file__, run_name="__main__")

    out = capsys.readouterr().out
    assert "ЛАБОРАТОРНАЯ РАБОТА №3 ВАРИАНТ 8" in out
    assert out.rstrip().endswith("=" * 60)

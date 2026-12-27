import pytest
from unittest import mock

from calculator import (
    AdvancedCalculator,
    Calculator,
    batch_calculate,
    build_insert_query,
    calculate_average,
    calculate_from_input,
    find_max,
    load_history,
    save_history,
)


# ---------- Параметризованные тесты (нетривиальные) ----------

@pytest.mark.parametrize(
    "a, b, expected",
    [
        (2, 3, 5),
        (-1, 1, 0),
        (0, 0, 0),
        (2.5, 2.5, 5.0),
    ],
)
def test_add_parametrized(a, b, expected):
    calc = Calculator()
    assert calc.add(a, b) == expected


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("2 + 2", 4.0),
        ("10 / 2", 5.0),
        ("3 * 4", 12.0),
        ("2 ** 3", 8.0),
    ],
)
def test_calculate_from_input_parametrized(expr, expected):
    assert calculate_from_input(expr) == expected


# ---------- Мок / стаб (нетривиальный) ----------

def test_save_history_calls_write(mocker_tmp_path):
    """Проверяем, что save_history реально пишет в файл через Path.write_text."""
    path = mocker_tmp_path / "history.txt"
    with mock.patch.object(type(path), "write_text") as mock_write:
        save_history(["a=1", "b=2"], path)
        mock_write.assert_called_once_with("a=1\nb=2", encoding="utf-8")


# ---------- Обычные тесты ----------

def test_subtract():
    assert Calculator().subtract(5, 2) == 3


def test_multiply():
    assert Calculator().multiply(3, 4) == 12


def test_divide():
    assert Calculator().divide(10, 2) == 5


def test_divide_by_zero():
    with pytest.raises(ValueError):
        Calculator().divide(10, 0)


def test_power():
    assert Calculator().power(2, 3) == 8


def test_power_negative():
    with pytest.raises(ValueError):
        Calculator().power(2, -1)


def test_sqrt():
    assert Calculator().sqrt(9) == 3


def test_sqrt_negative():
    with pytest.raises(ValueError):
        Calculator().sqrt(-1)


def test_factorial():
    assert Calculator().factorial(5) == 120


def test_factorial_negative():
    with pytest.raises(ValueError):
        Calculator().factorial(-1)


def test_history_and_clear():
    calc = Calculator()
    calc.add(1, 2)
    calc.multiply(3, 4)
    assert len(calc.get_history()) == 2
    calc.clear_history()
    assert calc.get_history() == []


def test_calculate_from_input_invalid():
    with pytest.raises(ValueError):
        calculate_from_input("2 +")


def test_load_history_missing(tmp_path):
    assert load_history(tmp_path / "missing.txt") == []


def test_save_and_load_history(tmp_path):
    path = tmp_path / "h.txt"
    save_history(["1+1=2"], path)
    assert load_history(path) == ["1+1=2"]


def test_calculate_average():
    assert calculate_average([1, 2, 3]) == 2


def test_calculate_average_empty():
    with pytest.raises(ValueError):
        calculate_average([])


def test_find_max():
    assert find_max([1, 5, 3]) == 5


def test_find_max_empty():
    with pytest.raises(ValueError):
        find_max([])


def test_build_insert_query():
    q = build_insert_query(1, "add")
    assert "VALUES (1, 'add')" in q


def test_build_insert_query_escape():
    q = build_insert_query(1, "it's")
    assert "it''s" in q


def test_build_insert_query_bad_user_id():
    with pytest.raises(TypeError):
        build_insert_query("1", "add")


def test_build_insert_query_empty_operation():
    with pytest.raises(ValueError):
        build_insert_query(1, "")


def test_advanced_memory():
    calc = AdvancedCalculator()
    calc.memory_add(10)
    assert calc.memory_recall() == 10
    calc.memory_clear()
    assert calc.memory_recall() == 0


def test_modulo():
    assert AdvancedCalculator().modulo(10, 3) == 1


def test_modulo_zero():
    with pytest.raises(ValueError):
        AdvancedCalculator().modulo(10, 0)


def test_batch_calculate():
    assert batch_calculate([1, 2, 3]) == [2, 4, 6]


@pytest.fixture
def mocker_tmp_path(tmp_path):
    return tmp_path
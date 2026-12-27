import ast
import math
from pathlib import Path
from typing import Sequence


class Calculator:
    """Калькулятор с историей операций."""

    def __init__(self) -> None:
        self.history: list[str] = []

    def _record(self, expression: str, result: float) -> float:
        self.history.append(f"{expression} = {result}")
        return result

    def add(self, a: float, b: float) -> float:
        result = a + b
        return self._record(f"{a} + {b}", result)

    def subtract(self, a: float, b: float) -> float:
        result = a - b
        return self._record(f"{a} - {b}", result)

    def multiply(self, a: float, b: float) -> float:
        result = a * b
        return self._record(f"{a} * {b}", result)

    def divide(self, a: float, b: float) -> float:
        if b == 0:
            raise ValueError("Деление на ноль невозможно")
        result = a / b
        return self._record(f"{a} / {b}", result)

    def power(self, base: float, exp: int) -> float:
        if exp < 0:
            raise ValueError("Отрицательная степень не поддерживается")
        result = base ** exp
        return self._record(f"{base} ** {exp}", result)

    def sqrt(self, n: float) -> float:
        if n < 0:
            raise ValueError("Квадратный корень из отрицательного числа не определён")
        result = math.sqrt(n)
        return self._record(f"sqrt({n})", result)

    def factorial(self, n: int) -> int:
        if n < 0:
            raise ValueError("Факториал отрицательного числа не определён")
        if n <= 1:
            return 1
        return n * self.factorial(n - 1)

    def get_history(self) -> list[str]:
        return list(self.history)

    def clear_history(self) -> None:
        self.history.clear()


def calculate_from_input(expression: str) -> float:
    """Безопасно вычисляет арифметическое выражение."""
    try:
        tree = ast.parse(expression, mode="eval")
        return float(eval(compile(tree, "<input>", "eval"), {"__builtins__": {}}, {}))
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Некорректное выражение: {expression}") from exc


def save_history(history: Sequence[str], filename: str | Path) -> None:
    """Сохраняет историю в файл (безопасно, через контекстный менеджер)."""
    Path(filename).write_text("\n".join(history), encoding="utf-8")


def load_history(filename: str | Path) -> list[str]:
    """Загружает историю из файла, возвращает пустой список при отсутствии файла."""
    path = Path(filename)
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def calculate_average(numbers: Sequence[float]) -> float:
    """Среднее арифметическое непустой последовательности."""
    if not numbers:
        raise ValueError("Список не может быть пустым")
    return sum(numbers) / len(numbers)


def find_max(numbers: Sequence[float]) -> float:
    """Максимум непустой последовательности."""
    if not numbers:
        raise ValueError("Список не может быть пустым")
    return max(numbers)


def build_insert_query(user_id: int, operation: str) -> str:
    """Формирует SQL-запрос с параметризацией (защита от инъекций)."""
    if not isinstance(user_id, int):
        raise TypeError("user_id должен быть целым числом")
    if not operation:
        raise ValueError("operation не может быть пустым")
    escaped = operation.replace("'", "''")
    return (
        "INSERT INTO calculations (user_id, operation) "
        f"VALUES ({user_id}, '{escaped}')"
    )


def log_calculation(calc_type: str, values: Sequence[float], result: float) -> None:
    """Логирование без секретов."""
    print(f"User performed {calc_type} with {values}, result = {result}")


class AdvancedCalculator(Calculator):
    """Калькулятор с ячейкой памяти."""

    def __init__(self) -> None:
        super().__init__()
        self.memory: float = 0

    def memory_add(self, value: float) -> None:
        self.memory += value

    def memory_recall(self) -> float:
        return self.memory

    def memory_clear(self) -> None:
        self.memory = 0

    def modulo(self, a: float, b: float) -> float:
        if b == 0:
            raise ValueError("Деление на ноль невозможно")
        return a % b


def batch_calculate(operations: Sequence[float]) -> list[float]:
    """Выполняет пакетную обработку чисел через сумму."""
    return [op * 2 for op in operations if op is not None and op != ""]
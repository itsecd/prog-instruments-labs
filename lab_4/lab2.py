import matplotlib.pyplot as plt
import numpy as np


PIVOT_TOLERANCE = 1e-15
HILBERT_SIZES = tuple(range(2, 11))
SEPARATOR = "=" * 60

NORM_METRICS = (
    (1, "1-норма:             "),
    (np.inf, "Бесконечная норма:   "),
    ("fro", "Норма Фробениуса:    "),
)
CONDITION_METRICS = (
    (1, "cond_1 (по 1-норме):            "),
    (np.inf, "cond_inf (по бесконечной норме): "),
    ("fro", "cond_fro (по норме Фробениуса): "),
)


def _find_pivot_row(matrix, column):
    """Найти строку с максимальным по модулю элементом."""
    pivot_row = column
    pivot_value = abs(matrix[column, column])
    for row in range(column + 1, len(matrix)):
        if abs(matrix[row, column]) > pivot_value:
            pivot_value = abs(matrix[row, column])
            pivot_row = row
    return pivot_row


def _forward_elimination(matrix, rhs):
    """Привести систему к верхнетреугольному виду."""
    for column in range(len(matrix)):
        pivot_row = _find_pivot_row(matrix, column)
        if pivot_row != column:
            matrix[[column, pivot_row]] = matrix[[pivot_row, column]]
            rhs[[column, pivot_row]] = rhs[[pivot_row, column]]

        if abs(matrix[column, column]) < PIVOT_TOLERANCE:
            raise ValueError(
                "Матрица вырождена (главный элемент близок к нулю)"
            )

        for row in range(column + 1, len(matrix)):
            factor = matrix[row, column] / matrix[column, column]
            matrix[row, column:] -= factor * matrix[column, column:]
            rhs[row] -= factor * rhs[column]


def _back_substitution(matrix, rhs):
    """Найти решение верхнетреугольной системы."""
    solution = np.zeros(len(matrix))
    for row in range(len(matrix) - 1, -1, -1):
        known_sum = np.dot(matrix[row, row + 1:], solution[row + 1:])
        solution[row] = (rhs[row] - known_sum) / matrix[row, row]
    return solution


def gauss_solve(A, b):
    """Решить СЛАУ методом Гаусса с выбором главного элемента."""
    matrix = A.astype(float).copy()
    rhs = b.astype(float).copy()
    _forward_elimination(matrix, rhs)
    return _back_substitution(matrix, rhs)


def hilbert(n):
    """Построить матрицу Гильберта порядка n."""
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            matrix[i, j] = 1.0 / (i + j + 1)
    return matrix


def _print_metrics(matrix, calculate, metrics):
    """Вычислить и вывести набор характеристик матрицы."""
    for order, label in metrics:
        value = calculate(matrix, order)
        print(f"{label}{value:.4f}")


def run_matrix_norms(matrix):
    print("\n--- Задание 1: Нормы матрицы ---")
    print("Матрица A:")
    print(matrix)
    _print_metrics(matrix, np.linalg.norm, NORM_METRICS)


def run_condition_numbers(matrix):
    print("\n--- Задание 2: Число обусловленности ---")
    _print_metrics(matrix, np.linalg.cond, CONDITION_METRICS)


def run_gauss_demo(A, b):
    print("\n--- Задание 3: Решение СЛАУ методом Гаусса ---")
    print("Вектор правой части b:")
    print(b)

    x_gauss = gauss_solve(A, b)
    print("Решение методом Гаусса (с выбором главного элемента):")
    print(x_gauss)

    x_numpy = np.linalg.solve(A, b)
    print("Решение встроенным методом numpy.linalg.solve:")
    print(x_numpy)

    error = np.linalg.norm(x_gauss - x_numpy, ord=np.inf)
    print(f"Максимальная погрешность (бесконечная норма): {error:.2e}")


def hilbert_condition_numbers(sizes):
    """Вычислить числа обусловленности для заданных размеров."""
    return [np.linalg.cond(hilbert(size), p=np.inf) for size in sizes]


def plot_hilbert_conditions(sizes, cond_numbers):
    """Построить график зависимости обусловленности от размера."""
    plt.figure(figsize=(8, 5))
    plt.semilogy(sizes, cond_numbers, 'o-', color='red', linewidth=2)
    plt.title('Рост числа обусловленности матрицы Гильберта')
    plt.xlabel('Размер матрицы n')
    plt.ylabel('Число обусловленности (логарифм. шкала)')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def run_hilbert_experiment():
    print("\n--- Задание 4: Исследование плохо обусловленных матриц ---")
    cond_numbers = hilbert_condition_numbers(HILBERT_SIZES)
    for size, cond in zip(HILBERT_SIZES, cond_numbers):
        print(f"n = {size:2d}: cond(H) = {cond:.2e}")
    plot_hilbert_conditions(HILBERT_SIZES, cond_numbers)


def main():
    print(SEPARATOR)
    print("ЛАБОРАТОРНАЯ РАБОТА №2 (ВАРИАНТ 2)")
    print(SEPARATOR)

    A = np.array([
        [4.0, 1.0, 0.0],
        [1.0, 4.0, 1.0],
        [0.0, 1.0, 4.0]
    ])
    b = np.array([1.0, 1.0, 1.0])

    run_matrix_norms(A)
    run_condition_numbers(A)
    run_gauss_demo(A, b)
    run_hilbert_experiment()

    print("\n" + SEPARATOR)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print(SEPARATOR)


if __name__ == "__main__":
    main()

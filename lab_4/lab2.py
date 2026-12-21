import numpy as np
import matplotlib.pyplot as plt


PIVOT_TOLERANCE = 1e-15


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
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            H[i, j] = 1.0 / (i + j + 1)
    return H


def run_matrix_norms(A):
    print("\n--- Задание 1: Нормы матрицы ---")
    print("Матрица A:")
    print(A)

    norm1 = np.linalg.norm(A, ord=1)
    norm_inf = np.linalg.norm(A, ord=np.inf)
    norm_fro = np.linalg.norm(A, ord='fro')

    print(f"1-норма:             {norm1:.4f}")
    print(f"Бесконечная норма:   {norm_inf:.4f}")
    print(f"Норма Фробениуса:    {norm_fro:.4f}")


def run_condition_numbers(A):
    cond_1 = np.linalg.cond(A, p=1)
    cond_inf = np.linalg.cond(A, p=np.inf)
    cond_fro = np.linalg.cond(A, p='fro')

    print("\n--- Задание 2: Число обусловленности ---")
    print(f"cond_1 (по 1-норме):            {cond_1:.4f}")
    print(f"cond_inf (по бесконечной норме): {cond_inf:.4f}")
    print(f"cond_fro (по норме Фробениуса): {cond_fro:.4f}")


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


def run_hilbert_experiment():
    print("\n--- Задание 4: Исследование плохо обусловленных матриц ---")

    sizes = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    cond_numbers = []

    for n in sizes:
        H = hilbert(n)
        cond = np.linalg.cond(H, p=np.inf)
        cond_numbers.append(cond)
        print(f"n = {n:2d}: cond(H) = {cond:.2e}")

    plt.figure(figsize=(8, 5))
    plt.semilogy(sizes, cond_numbers, 'o-', color='red', linewidth=2)
    plt.title('Рост числа обусловленности матрицы Гильберта')
    plt.xlabel('Размер матрицы n')
    plt.ylabel('Число обусловленности (логарифм. шкала)')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def main():
    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №2 (ВАРИАНТ 2)")
    print("=" * 60)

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

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    main()

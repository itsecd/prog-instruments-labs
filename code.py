import copy


def read_matrix(name="матрицу"):
    """Читает матрицу с клавиатуры."""
    while True:
        try:
            rows = int(input(f"Введите количество строк {name}: "))
            cols = int(input(f"Введите количество столбцов {name}: "))
            if rows <= 0 or cols <= 0:
                print("Размеры должны быть положительными!")
                continue
            print(f"Введите {rows} строк по {cols} чисел через пробел:")
            matrix = []
            for i in range(rows):
                row = list(map(float, input(f"  строка {i + 1}: ").split()))
                if len(row) != cols:
                    raise ValueError("Неверное количество элементов в строке")
                matrix.append(row)
            return matrix
        except ValueError as e:
            print(f"Ошибка ввода: {e}. Попробуйте снова.\n")


def print_matrix(matrix, title="Результат"):
    """Печатает матрицу красиво."""
    print(f"\n{title}:")
    if not matrix:
        print("  (пусто)")
        return
    width = max(len(f"{x:g}") for row in matrix for x in row)
    for row in matrix:
        print("  [ " + "  ".join(f"{x:>{width}g}" for x in row) + " ]")
    print()


def add_matrices(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise ValueError("Размеры матриц не совпадают")
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def multiply_matrices(a, b):
    if len(a[0]) != len(b):
        raise ValueError("Число столбцов A != числу строк B")
    result = [[0.0] * len(b[0]) for _ in range(len(a))]
    for i in range(len(a)):
        for j in range(len(b[0])):
            for k in range(len(b)):
                result[i][j] += a[i][k] * b[k][j]
    return result


def transpose(matrix):
    return [list(row) for row in zip(*matrix)]


def determinant(matrix):
    """Определитель методом Гаусса с выбором главного элемента."""
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("Матрица должна быть квадратной")
    m = copy.deepcopy(matrix)
    det = 1.0
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(m[r][i]))
        if abs(m[pivot][i]) < 1e-12:
            return 0.0
        if pivot != i:
            m[i], m[pivot] = m[pivot], m[i]
            det = -det
        det *= m[i][i]
        for r in range(i + 1, n):
            factor = m[r][i] / m[i][i]
            for c in range(i, n):
                m[r][c] -= factor * m[i][c]
    return det


def inverse(matrix):
    """Обратная матрица методом Гаусса-Жордана."""
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("Матрица должна быть квадратной")
    det = determinant(matrix)
    if abs(det) < 1e-12:
        raise ValueError("Матрица вырождена, обратной не существует")
    aug = [list(map(float, matrix[i])) + [1.0 if i == j else 0.0 for j in range(n)]
           for i in range(n)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(aug[r][i]))
        aug[i], aug[pivot] = aug[pivot], aug[i]
        div = aug[i][i]
        aug[i] = [x / div for x in aug[i]]
        for r in range(n):
            if r != i and abs(aug[r][i]) > 1e-12:
                factor = aug[r][i]
                aug[r] = [aug[r][c] - factor * aug[i][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def solve_slae(a, b):
    """Решение СЛАУ Ax=b методом Гаусса. b — вектор-столбец."""
    n = len(a)
    if any(len(row) != n for row in a) or len(b) != n:
        raise ValueError("Размеры не согласованы")
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(aug[r][i]))
        if abs(aug[pivot][i]) < 1e-12:
            raise ValueError("Система вырождена или несовместна")
        aug[i], aug[pivot] = aug[pivot], aug[i]
        for r in range(i + 1, n):
            factor = aug[r][i] / aug[i][i]
            for c in range(i, n + 1):
                aug[r][c] -= factor * aug[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(aug[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (aug[i][n] - s) / aug[i][i]
    return x


def main():
    menu = """
=== КАЛЬКУЛЯТОР МАТРИЦ ===
1. Сложение матриц (A + B)
2. Умножение матриц (A * B)
3. Транспонирование
4. Определитель
5. Обратная матрица
6. Решение СЛАУ (Ax = b)
0. Выход
"""
    while True:
        print(menu)
        choice = input("Выберите пункт: ").strip()
        try:
            if choice == "1":
                a = read_matrix("A")
                b = read_matrix("B")
                print_matrix(add_matrices(a, b), "A + B")
            elif choice == "2":
                a = read_matrix("A")
                b = read_matrix("B")
                print_matrix(multiply_matrices(a, b), "A * B")
            elif choice == "3":
                a = read_matrix("A")
                print_matrix(transpose(a), "Aᵀ")
            elif choice == "4":
                a = read_matrix("A")
                print(f"\nОпределитель = {determinant(a):.6g}\n")
            elif choice == "5":
                a = read_matrix("A")
                print_matrix(inverse(a), "A⁻¹")
            elif choice == "6":
                a = read_matrix("матрицу A")
                n = len(a)
                print(f"Введите вектор b ({n} чисел через пробел):")
                b = list(map(float, input().split()))
                if len(b) != n:
                    raise ValueError("Неверная длина вектора b")
                x = solve_slae(a, b)
                print("\nРешение:")
                for i, v in enumerate(x, 1):
                    print(f"  x{i} = {v:.6g}")
                print()
            elif choice == "0":
                print("Пока!")
                break
            else:
                print("Нет такого пункта.")
        except ValueError as e:
            print(f"\n[Ошибка] {e}\n")
        except KeyboardInterrupt:
            print("\nВыход.")
            break


if __name__ == "__main__":
    main()

import logging
import time

import matplotlib.pyplot as plt
import numpy as np


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(funcName)s | %(message)s",
    handlers=[
        logging.FileHandler("lab8.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

logger.info("QR decomposition laboratory started")

print("=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА №8 (Вариант 8)")
print("=" * 60)

# ============================================================
# ЗАДАНИЕ 1: Классический метод Грама-Шмидта
# ============================================================


def gram_schmidt_classical(A):
    """
    Классический метод Грама-Шмидта для QR-разложения.
    Возвращает Q и R.
    """
    logger.info("Classical Gram-Schmidt started: matrix_shape=%s", A.shape)
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        if R[j, j] < 1e-15:
            logger.error("Linearly dependent column detected: column=%d", j)
            raise ValueError(f"Столбец {j} линейно зависим")
        Q[:, j] = v / R[j, j]
    logger.info("Classical Gram-Schmidt completed successfully")
    return Q, R


# ============================================================
# ЗАДАНИЕ 2: Модифицированный метод Грама-Шмидта
# ============================================================


def gram_schmidt_modified(A):
    """
    Модифицированный метод Грама-Шмидта (более устойчивый)
    Возвращает Q и R.
    """
    logger.info("Modified Gram-Schmidt started: matrix_shape=%s", A.shape)
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    V = A.astype(float).copy()
    for i in range(n):
        R[i, i] = np.linalg.norm(V[:, i])
        if R[i, i] < 1e-15:
            logger.error("Linearly dependent column detected: column=%d", i)
            raise ValueError(f"Столбец {i} линейно зависим")
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = np.dot(Q[:, i], V[:, j])
            V[:, j] = V[:, j] - R[i, j] * Q[:, i]
    logger.info("Modified Gram-Schmidt completed successfully")
    return Q, R


# ============================================================
# ЗАДАНИЕ 3: Метод Хаусхолдера
# ============================================================


def householder(A):
    """
    QR-разложение методом отражений Хаусхолдера.
    Возвращает Q и R.
    """
    logger.info("Householder decomposition started: matrix_shape=%s", A.shape)
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for k in range(n):
        x = R[k:, k].copy()  # Формируем вектор v для отражения
        if np.linalg.norm(x) < 1e-15:
            logger.warning("Zero column skipped in Householder decomposition: column=%d", k)
            continue
        v = x.copy()
        v[0] = v[0] + np.sign(v[0]) * np.linalg.norm(x)
        v = v / np.linalg.norm(v)
        # Применяем отражение к R
        R[k:, k:] = R[k:, k:] - 2 * np.outer(v, np.dot(v, R[k:, k:]))
        # Накопление Q
        H = np.eye(m)
        H[k:, k:] = H[k:, k:] - 2 * np.outer(v, v)
        Q = Q @ H
    logger.info("Householder decomposition completed successfully")
    return Q[:, :n], R[:n, :n]


# ============================================================
# ЗАДАНИЕ 4: Метод Гивенса
# ============================================================


def givens(A):
    """
    QR-разложение методом вращений Гивенса.
    Возвращает Q и R.
    """
    logger.info("Givens decomposition started: matrix_shape=%s", A.shape)
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for j in range(n):
        for i in range(m - 1, j, -1):
            a = R[i - 1, j]
            b = R[i, j]
            if abs(b) < 1e-15:
                continue
            # Вычисляем c и s
            r = np.sqrt(a * a + b * b)
            c = a / r
            s = -b / r
            # Применяем вращение к R
            G = np.eye(m)
            G[i - 1, i - 1] = c
            G[i, i] = c
            G[i - 1, i] = -s
            G[i, i - 1] = s
            R = G @ R
            Q = Q @ G.T
    logger.info("Givens decomposition completed successfully")
    return Q[:, :n], R[:n, :n]


# ============================================================
# ЗАДАНИЕ 1-4: Применение всех методов к матрице варианта
# ============================================================

# Матрица A и вектор b по Варианту 8
A = np.array([
    [5.0, -2.0, 0.0],
    [-2.0, 5.0, -2.0],
    [0.0, -2.0, 5.0]
])

print("\n--- Задания 1-4: Все методы QR для матрицы варианта ---")
print("Матрица A:")
print(A)

methods = [
    ("Классич. Г-Ш", gram_schmidt_classical),
    ("Модифиц. Г-Ш", gram_schmidt_modified),
    ("Хаусхолдер", householder),
    ("Гивенс", givens)
]

logger.info("QR methods evaluation started: methods_count=%d", len(methods))

for name, method in methods:
    Q, R = method(A)
    print(f"\n{name}:")
    print("Q =")
    print(Q)
    print("R =")
    print(R)
    I = np.eye(Q.shape[1])
    orth_err = np.linalg.norm(Q.T @ Q - I, ord='fro')
    qr_err = np.linalg.norm(A - Q @ R, ord='fro')
    logger.info(
        "QR result checked: method=%s, orthogonality_error=%.3e, qr_error=%.3e",
        name,
        orth_err,
        qr_err,
    )
    print(f"Ошибка ортогональности ||Q^T Q - I||_F = {orth_err:.2e}")
    print(f"Ошибка разложения ||A - QR||_F = {qr_err:.2e}")

# ============================================================
# ЗАДАНИЕ 5: Сравнение методов
# ============================================================

print("\n--- Задание 5: Сравнение методов ---")
print(f"{'Метод':<18} {'||Q^T Q - I||':<20} {'||A - QR||':<20} {'Время (мс)':<12}")
print("-" * 75)

logger.info("Methods performance comparison started")
for name, method in methods:
    start = time.time()
    try:
        Q, R = method(A)
        elapsed = (time.time() - start) * 1000
        # Проверка ортогональности Q
        I = np.eye(Q.shape[1])
        orth_err = np.linalg.norm(Q.T @ Q - I, ord='fro')
        # Проверка точности разложения
        qr_err = np.linalg.norm(A - Q @ R, ord='fro')
        logger.info(
            "Method evaluated: method=%s, time_ms=%.3f, "
            "orthogonality_error=%.3e, qr_error=%.3e",
            name,
            elapsed,
            orth_err,
            qr_err,
        )
        print(f"{name:<18} {orth_err:<20.2e} {qr_err:<20.2e} {elapsed:<12.2f}")
    except Exception:
        logger.exception("Method evaluation failed: method=%s", name)
        print(f"{name:<18} {'ОШИБКА':<20}")

# ============================================================
# ЗАДАНИЕ 6: Решение СЛАУ через QR-разложение
# ============================================================

print("\n--- Задание 6: Решение СЛАУ Ax = b ---")
b = np.array([1.0, 0.0, 1.0])
print(f"Вектор b: {b}")

logger.info("Linear system solving started: matrix_shape=%s", A.shape)

# Решаем через QR-разложение (методом Хаусхолдера)
Q, R = householder(A)
# Q^T b
qtb = Q.T @ b
# Обратный ход для верхнетреугольной системы R x = Q^T b
n = A.shape[1]
x = np.zeros(n)
for i in range(n - 1, -1, -1):
    x[i] = (qtb[i] - np.dot(R[i, i + 1:], x[i + 1:])) / R[i, i]
print(f"Решение QR-методом: {x}")

# Сравнение с numpy.linalg.solve
x_np = np.linalg.solve(A, b)
solution_difference = np.linalg.norm(x - x_np)
logger.info(
    "Linear system solved: solution_difference=%.3e",
    solution_difference,
)
print(f"Решение numpy.linalg.solve: {x_np}")
print(f"Разница: {solution_difference:.2e}")

# ============================================================
# ЗАДАНИЕ 7: Исследование устойчивости
# ============================================================

print("\n--- Задание 7: Исследование устойчивости ---")
# Матрица Гильберта (плохо обусловленная)


def hilbert(n):
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            H[i, j] = 1.0 / (i + j + 1)
    return H


sizes = [3, 4, 5, 6, 7, 8]
errors = {name: [] for name, _ in methods}

logger.info("Stability testing started: matrix_sizes=%s", sizes)

for n in sizes:
    H = hilbert(n)
    for name, method in methods:
        try:
            Q, R = method(H)
            I = np.eye(Q.shape[1])
            orth_err = np.linalg.norm(Q.T @ Q - I, ord='fro')
            errors[name].append(orth_err)
        except Exception:
            logger.exception(
                "Stability test failed: method=%s, matrix_size=%d",
                name,
                n,
            )
            errors[name].append(np.nan)
    logger.info("Stability test completed: matrix_size=%d", n)

# Строим график
plt.figure(figsize=(8, 5))
for name in errors:
    if not np.isnan(errors[name]).all():
        plt.semilogy(sizes, errors[name], 'o-', label=name)
plt.title('Ошибка ортогональности Q для матрицы Гильберта')
plt.xlabel('Размер матрицы n')
plt.ylabel('||Q^T Q - I||')
plt.legend()
plt.grid(True)
logger.info("Stability plot created successfully")
plt.show()

print("\n" + "=" * 60)
print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
print("=" * 60)

logger.info("QR decomposition laboratory finished successfully")

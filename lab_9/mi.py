import sys
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

def load_config(env: str):
    """Послойная загрузка: base.yaml -> {env}.yaml (merge)."""
    base = OmegaConf.load("configs/base.yaml")
    env_cfg = OmegaConf.load(f"configs/{env}.yaml")
    # Убираем служебный ключ defaults, если он есть
    if "defaults" in env_cfg:
        del env_cfg["defaults"]
    cfg = OmegaConf.merge(base, env_cfg)
    return cfg

def gram_schmidt_classical(A, tol):
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        if R[j, j] < tol:
            raise ValueError(f"Столбец {j} линейно зависим")
        Q[:, j] = v / R[j, j]
    return Q, R

def gram_schmidt_modified(A, tol):
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    V = A.astype(float).copy()
    for i in range(n):
        R[i, i] = np.linalg.norm(V[:, i])
        if R[i, i] < tol:
            raise ValueError(f"Столбец {i} линейно зависим")
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = np.dot(Q[:, i], V[:, j])
            V[:, j] = V[:, j] - R[i, j] * Q[:, i]
    return Q, R

def householder(A, tol):
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for k in range(n):
        x = R[k:, k].copy()
        if np.linalg.norm(x) < tol:
            continue
        v = x.copy()
        v[0] = v[0] + np.sign(v[0] if v[0] != 0 else 1.0) * np.linalg.norm(x)
        v = v / np.linalg.norm(v)
        R[k:, k:] = R[k:, k:] - 2 * np.outer(v, v @ R[k:, k:])
        H = np.eye(m)
        H[k:, k:] = H[k:, k:] - 2 * np.outer(v, v)
        Q = Q @ H
    return Q[:, :n], R[:n, :n]

def givens(A, tol):
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for j in range(n):
        for i in range(m - 1, j, -1):
            a = R[i-1, j]
            b = R[i, j]
            if abs(b) < tol:
                continue
            r = np.hypot(a, b)
            c = a / r
            s = -b / r
            G = np.eye(m)
            G[i-1, i-1] = c
            G[i, i] = c
            G[i-1, i] = -s
            G[i, i-1] = s
            R = G @ R
            Q = Q @ G.T
    return Q[:, :n], R[:n, :n]

def main():
    env = sys.argv[1] if len(sys.argv) > 1 else "dev"
    cfg = load_config(env)

    sep = cfg.report.separator * cfg.report.separator_width
    print(sep)
    print(cfg.report.lab_title)
    print(f"Environment: {env} | log level: {cfg.logging.level}")
    print(sep)

    tol = float(cfg.task5.tol)

    n = int(cfg.task5.n)
    start = int(cfg.task5.start)
    A = np.array(
        [[i ** j for j in range(n)] for i in range(start, start + n)],
        dtype=float,
    )

    print("\n--- Задание 5: Сравнение методов ---")
    if cfg.report.print_matrix:
        print(f"Матрица A (Вандермонда {n}×{n}):")
        print(A)

    methods = [
        ("Классич. Г-Ш", gram_schmidt_classical),
        ("Модифиц. Г-Ш", gram_schmidt_modified),
        ("Хаусхолдер",   householder),
        ("Гивенс",       givens),
    ]

    Q_ref, R_ref = np.linalg.qr(A)
    if cfg.report.print_table:
        print(f"\n{'Метод':<16} {'||QᵀQ-I||':<16} {'||QR-A||':<16} {'||Q-Q_ref||':<16}")
        print("-" * 66)

    enabled = list(cfg.methods.enabled)
    for name, func in methods:
        if name not in enabled:
            continue
        Q, R = func(A, tol)
        orth = np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]))
        resid = np.linalg.norm(Q @ R - A)
        diff = min(np.linalg.norm(Q - Q_ref), np.linalg.norm(Q + Q_ref))
        if cfg.report.print_table:
            print(f"{name:<16} {orth:<16.3e} {resid:<16.3e} {diff:<16.3e}")

    print("\n--- Задание 6: Решение СЛАУ Ax = b через QR ---")
    b = np.array(list(cfg.task6.b), dtype=float)
    if len(b) != n:
        print(f"[WARN] Длина b ({len(b)}) не совпадает с n ({n}). " f"Используем b = 1..{n}")
        b = np.arange(1, n + 1, dtype=float)
    Q, R = householder(A, tol)
    x_qr = np.linalg.solve(R, Q.T @ b)
    x_np = np.linalg.solve(A, b)
    print("x (QR):", x_qr)
    print("x (np):", x_np)
    print("Разность:", np.linalg.norm(x_qr - x_np))

    print("\n" + sep)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print(sep)


if __name__ == "__main__":
    main()
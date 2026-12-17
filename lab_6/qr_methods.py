import numpy as np

def gram_schmidt_classical(A):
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
            raise ValueError(f"Столбец {j} линейно зависим")
        Q[:, j] = v / R[j, j]
    return Q, R

def gram_schmidt_modified(A):
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    V = A.astype(float).copy()
    for i in range(n):
        R[i, i] = np.linalg.norm(V[:, i])
        if R[i, i] < 1e-15:
            raise ValueError(f"Столбец {i} линейно зависим")
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = np.dot(Q[:, i], V[:, j])
            V[:, j] = V[:, j] - R[i, j] * Q[:, i]
    return Q, R

def householder(A):
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for k in range(n):
        x = R[k:, k].copy()
        if np.linalg.norm(x) < 1e-15:
            continue
        v = x.copy()
        v[0] = v[0] + np.sign(v[0] if v[0] != 0 else 1.0) * np.linalg.norm(x)
        v = v / np.linalg.norm(v)
        R[k:, k:] = R[k:, k:] - 2 * np.outer(v, v @ R[k:, k:])
        H = np.eye(m)
        H[k:, k:] = H[k:, k:] - 2 * np.outer(v, v)
        Q = Q @ H
    return Q[:, :n], R[:n, :n]

def givens(A):
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for j in range(n):
        for i in range(m - 1, j, -1):
            a = R[i-1, j]
            b = R[i, j]
            if abs(b) < 1e-15:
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
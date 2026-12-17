import numpy as np
import pytest
from unittest.mock import patch
from qr_methods import (
    gram_schmidt_classical,
    gram_schmidt_modified,
    householder,
    givens,
)

@pytest.fixture
def vandermonde_5x5():
    n = 5
    return np.array([[i**j for j in range(n)] for i in range(1, n+1)], dtype=float)

@pytest.fixture
def simple_3x2():
    return np.array([[1.0, 2.0],
                     [3.0, 4.0],
                     [5.0, 6.0]])

@pytest.mark.parametrize("method", [
    gram_schmidt_classical,
    gram_schmidt_modified,
    householder,
    givens,
])
def test_qr_decomposition_orthogonality(method, simple_3x2):
    Q, R = method(simple_3x2)
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-10)
    assert np.allclose(Q @ R, simple_3x2, atol=1e-10)

@pytest.mark.parametrize("method", [
    gram_schmidt_classical,
    gram_schmidt_modified,
    householder,
    givens,
])
def test_qr_vandermonde_residual(method, vandermonde_5x5):
    Q, R = method(vandermonde_5x5)
    assert np.linalg.norm(Q @ R - vandermonde_5x5) < 1e-9

@pytest.mark.parametrize("method", [gram_schmidt_classical, gram_schmidt_modified])
def test_linear_dependent_columns_raise(method):
    A = np.array([[1.0, 2.0],
                  [2.0, 4.0]])
    with pytest.raises(ValueError, match="линейно зависим"):
        method(A)

@pytest.mark.parametrize("method", [gram_schmidt_classical, gram_schmidt_modified])
def test_zero_column_raises(method):
    A = np.array([[0.0, 1.0],
                  [0.0, 2.0]])
    with pytest.raises(ValueError):
        method(A)

def test_classical_calls_norm(simple_3x2):
    with patch("qr_methods.np.linalg.norm", wraps=np.linalg.norm) as mock_norm:
        gram_schmidt_classical(simple_3x2)
        assert mock_norm.called

def test_modified_calls_dot(simple_3x2):
    with patch("qr_methods.np.dot", wraps=np.dot) as mock_dot:
        gram_schmidt_modified(simple_3x2)
        assert mock_dot.called

@pytest.mark.parametrize("method", [householder, givens])
def test_householder_givens_match_reference(method, vandermonde_5x5):
    Q, R = method(vandermonde_5x5)
    Q_ref, R_ref = np.linalg.qr(vandermonde_5x5)
    assert np.allclose(np.abs(Q @ R), np.abs(Q_ref @ R_ref), atol=1e-9)

def test_identity_matrix():
    A = np.eye(4)
    Q, R = householder(A)
    assert np.allclose(np.abs(Q), np.eye(4), atol=1e-12)
    assert np.allclose(np.abs(R), np.eye(4), atol=1e-12)

def test_rectangular_matrix(simple_3x2):
    Q, R = givens(simple_3x2)
    assert Q.shape == (3, 2)
    assert R.shape == (2, 2)
    assert np.allclose(Q @ R, simple_3x2, atol=1e-10)

def test_zero_leading_element():
    A = np.array([[0.0, 1.0],
                  [1.0, 0.0]])
    Q, R = householder(A)
    assert np.allclose(Q @ R, A, atol=1e-10)
"""Objective functions, proximal operators, Lipschitz bounds, and evaluation metrics."""

import numpy as np


def soft_threshold(v: np.ndarray, tau: float) -> np.ndarray:
    """Proximal operator for tau * ||x||_1."""
    return np.sign(v) * np.maximum(np.abs(v) - tau, 0.0)


def lasso_objective(A: np.ndarray, b: np.ndarray, x: np.ndarray, lam: float) -> float:
    n = A.shape[0]
    r = A @ x - b
    return 0.5 * np.dot(r, r) / n + lam * float(np.sum(np.abs(x)))


def logistic_loss_and_grad(A: np.ndarray, y: np.ndarray, x: np.ndarray):
    """Smooth logistic loss and gradient."""
    n = A.shape[0]
    z = y * (A @ x)
    loss = np.mean(np.logaddexp(0.0, -z))
    prob = np.where(z >= 0, np.exp(-z) / (1.0 + np.exp(-z)), 1.0 / (1.0 + np.exp(z)))
    grad = -(A.T @ (y * prob)) / n
    return float(loss), grad


def logistic_objective(A: np.ndarray, y: np.ndarray, x: np.ndarray, lam: float) -> float:
    loss, _ = logistic_loss_and_grad(A, y, x)
    return loss + lam * float(np.sum(np.abs(x)))


def compute_lipschitz_lasso(A: np.ndarray) -> float:
    n = A.shape[0]
    return (np.linalg.norm(A, ord=2) ** 2) / n


def compute_lipschitz_logistic(A: np.ndarray) -> float:
    n = A.shape[0]
    return (np.linalg.norm(A, ord=2) ** 2) / (4.0 * n)


def iters_to_tol(objs: np.ndarray, f_star: float, tol: float = 1e-6):
    idx = np.where(objs - f_star <= tol)[0]
    return int(idx[0]) if len(idx) > 0 else None


def support_f1(x_hat: np.ndarray, x_true: np.ndarray, thresh: float = 1e-3) -> float:
    pred = np.abs(x_hat) > thresh
    true = np.abs(x_true) > thresh
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return float(2 * prec * rec / (prec + rec))

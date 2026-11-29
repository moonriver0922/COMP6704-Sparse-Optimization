"""Synthetic benchmark generators for LASSO, logistic regression, and compressed sensing."""

import numpy as np


def generate_correlated_design(rng, n: int, d: int, rho_corr: float) -> np.ndarray:
    """Generate standardized n x d design matrix with optional AR(1) column correlation."""
    if rho_corr > 0.0:
        A = np.empty((n, d), dtype=np.float64)
        A[:, 0] = rng.standard_normal(n)
        scale = np.sqrt(1.0 - rho_corr ** 2)
        for j in range(1, d):
            A[:, j] = rho_corr * A[:, j - 1] + scale * rng.standard_normal(n)
    else:
        A = rng.standard_normal((n, d))
    A -= A.mean(axis=0, keepdims=True)
    A /= (A.std(axis=0, keepdims=True) + 1e-12)
    return A


def generate_lasso_data(
    n: int,
    d: int,
    s: int,
    rho_corr: float = 0.0,
    noise_std: float = 0.15,
    seed: int = 42,
):
    """Generate LASSO regression problem with held-out test set."""
    rng = np.random.default_rng(seed)
    A = generate_correlated_design(rng, n, d, rho_corr)
    x_true = np.zeros(d)
    support = rng.choice(d, size=s, replace=False)
    x_true[support] = rng.choice([-1.0, 1.0], size=s) * rng.uniform(0.8, 2.0, size=s)
    b = A @ x_true + noise_std * rng.standard_normal(n)

    A_test = generate_correlated_design(rng, max(200, n // 3), d, rho_corr)
    b_test = A_test @ x_true + noise_std * rng.standard_normal(A_test.shape[0])
    lam_max = float(np.max(np.abs(A.T @ b)) / n)
    return A, b, x_true, A_test, b_test, lam_max


def generate_logistic_data(
    n: int,
    d: int,
    s: int,
    rho_corr: float = 0.8,
    seed: int = 2026,
):
    """Generate sparse binary classification dataset for L1-regularized logistic regression."""
    rng = np.random.default_rng(seed)
    A = generate_correlated_design(rng, n, d, rho_corr)
    x_true = np.zeros(d)
    support = rng.choice(d, size=s, replace=False)
    x_true[support] = rng.choice([-1.0, 1.0], size=s) * rng.uniform(0.6, 1.5, size=s)
    probs = 1.0 / (1.0 + np.exp(-(A @ x_true)))
    y = np.where(rng.uniform(size=n) < probs, 1.0, -1.0)

    A_test = generate_correlated_design(rng, n // 2, d, rho_corr)
    probs_test = 1.0 / (1.0 + np.exp(-(A_test @ x_true)))
    y_test = np.where(rng.uniform(size=A_test.shape[0]) < probs_test, 1.0, -1.0)
    lam_max = float(np.max(np.abs(A.T @ (0.5 * y))) / n)
    return A, y, x_true, A_test, y_test, lam_max

"""Solvers for L1-regularized logistic regression."""

import time
import numpy as np

from src.objectives import (
    compute_lipschitz_logistic,
    logistic_loss_and_grad,
    logistic_objective,
    soft_threshold,
)


def subgradient_logistic(A, y, lam, max_iter=600, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_logistic(A)
    alpha0 = 1.0 / L
    x = np.zeros(d)
    x_best = x.copy()
    best_obj = logistic_objective(A, y, x, lam)
    objs = [best_obj]
    times = [0.0]
    t0 = time.perf_counter()

    for k in range(max_iter):
        _, grad = logistic_loss_and_grad(A, y, x)
        x = x - (alpha0 / np.sqrt(k + 1.0)) * (grad + lam * np.sign(x))
        obj = logistic_objective(A, y, x, lam)
        if obj < best_obj:
            best_obj = obj
            x_best = x.copy()
        objs.append(best_obj)
        times.append(time.perf_counter() - t0)
    return x_best, np.array(objs), np.array(times)


def ista_logistic(A, y, lam, max_iter=600, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_logistic(A)
    step = 1.0 / L
    x = np.zeros(d)
    objs = [logistic_objective(A, y, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        _, grad = logistic_loss_and_grad(A, y, x)
        x = soft_threshold(x - step * grad, step * lam)
        objs.append(logistic_objective(A, y, x, lam))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times)


def fista_logistic(A, y, lam, max_iter=600, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_logistic(A)
    step = 1.0 / L
    x = np.zeros(d)
    yk = x.copy()
    t = 1.0
    objs = [logistic_objective(A, y, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        _, grad = logistic_loss_and_grad(A, y, yk)
        x_next = soft_threshold(yk - step * grad, step * lam)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        yk = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
        objs.append(logistic_objective(A, y, x, lam))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times)


def ar_fista_logistic(A, y, lam, max_iter=600, eta=1.5):
    n, d = A.shape
    v = np.ones(d) / np.sqrt(d)
    for _ in range(5):
        v = A.T @ (A @ v) / n
        v /= (np.linalg.norm(v) + 1e-12)
    L_k = max(0.125 * float(np.dot(v, A.T @ (A @ v) / n)), 1e-3)

    x = np.zeros(d)
    yk = x.copy()
    t = 1.0
    restarts = 0
    objs = [logistic_objective(A, y, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        fy, grad = logistic_loss_and_grad(A, y, yk)
        L_k = max(L_k / 1.15, 1e-6)
        while True:
            step = 1.0 / L_k
            x_next = soft_threshold(yk - step * grad, step * lam)
            diff = x_next - yk
            fx, _ = logistic_loss_and_grad(A, y, x_next)
            quad = fy + np.dot(grad, diff) + 0.5 * L_k * np.dot(diff, diff)
            if fx <= quad + 1e-12:
                break
            L_k *= eta

        if float(np.dot(yk - x_next, x_next - x)) > 0.0:
            t_next = 1.0
            yk = x_next.copy()
            restarts += 1
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            yk = x_next + ((t - 1.0) / t_next) * (x_next - x)

        x = x_next
        t = t_next
        objs.append(fx + lam * float(np.sum(np.abs(x))))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times), restarts

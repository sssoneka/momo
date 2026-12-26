from time import perf_counter

import numpy as np

from problem import loss_and_grad


def _armijo(fun, z, f, p, slope):
    """Делим шаг пополам, пока не выполнится условие Армихо."""
    alpha = 1.0
    for attempt in range(1, 51):
        trial = z + alpha * p
        val, grad = fun(trial)
        if (np.isfinite(val) and np.isfinite(grad).all()
                and val <= f + 1e-4 * alpha * slope):
            return trial, val, grad, alpha, attempt
        alpha *= 0.5
    return None


def _update(H, s, r):
    """Обновляем матрицу BFGS по шагу s и изменению градиента r."""
    curvature = s @ r
    # Если кривизна слишком мала, оставляем прежнюю матрицу.
    if curvature <= 1e-10 * np.linalg.norm(s) * np.linalg.norm(r):
        return H, False
    # Так не приходится перемножать две полные матрицы.
    Hr = H @ r
    v = s / curvature
    cross = np.outer(v, Hr)
    updated = H + (curvature + r @ Hr) * np.outer(v, v) - (cross + cross.T)
    if not np.isfinite(updated).all():
        return H, False
    return updated, True


def _minimize(fun, z0, tol, max_iter, quasi_newton, save_path=False):
    """Оба метода используют один и тот же поиск шага."""
    start = perf_counter()
    z = np.array(z0, dtype=float, copy=True)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all():
        raise ValueError("Нужен непустой конечный вектор z0")
    if not np.isfinite(tol) or tol <= 0 or max_iter < 0:
        raise ValueError("Требуются tol > 0 и max_iter >= 0")
    f, g = fun(z)
    if not (np.isfinite(f) and np.isfinite(g).all()):
        raise ValueError("Не удалось вычислить функцию или градиент на старте")
    H = np.eye(z.size) if quasi_newton else None
    h = dict(path=[], loss=[], grad_norm=[], time=[], alpha=[], status="max_iter",
             n_eval=1, skipped=0, resets=0)

    def record():
        if save_path:
            h["path"].append(z.copy())
        h["loss"].append(float(f))
        h["grad_norm"].append(float(np.linalg.norm(g, np.inf)))
        h["time"].append(perf_counter() - start)

    record()
    for _ in range(max_iter):
        if h["grad_norm"][-1] <= tol:
            break
        p = -(H @ g) if quasi_newton else -g
        slope = g @ p
        if not np.isfinite(slope) or slope >= 0:
            if quasi_newton:
                H = np.eye(z.size)
                h["resets"] += 1
            p, slope = -g, -(g @ g)
        accepted = _armijo(fun, z, f, p, slope)
        if accepted is None:
            h["n_eval"] += 50
            h["status"] = "line_search_failed"
            break
        zn, fn, gn, alpha, attempts = accepted
        h["n_eval"] += attempts
        h["alpha"].append(alpha)
        if quasi_newton:
            H, ok = _update(H, zn - z, gn - g)
            h["skipped"] += int(not ok)
        z, f, g = zn, fn, gn
        record()
    if h["grad_norm"][-1] <= tol:
        h["status"] = "converged"
    h["time"][-1] = perf_counter() - start
    return z, h


def gradient_descent(z0, y, b, tol=1e-6, max_iter=10000, save_path=False):
    return _minimize(lambda z: loss_and_grad(z, y, b), z0, tol, max_iter, False, save_path)


def bfgs(z0, y, b, tol=1e-6, max_iter=10000, save_path=False):
    return _minimize(lambda z: loss_and_grad(z, y, b), z0, tol, max_iter, True, save_path)

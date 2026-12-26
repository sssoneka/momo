import numpy as np

__all__ = ["generate_data", "initial_point", "loss_and_grad"]


def _pack(half_lives, amplitudes):
    """Собираем логарифмы скоростей и амплитуд в один вектор."""
    rates = np.log(2.0) / np.asarray(half_lives, dtype=float)
    return np.log(np.concatenate((rates, amplitudes.ravel())))


def _components(z, T):
    """Считаем вклад каждой фазы по дням."""
    t = np.arange(1, T + 1, dtype=float)
    rt = np.exp(z[:2, None]) * t
    log_amplitudes = z[2:].reshape(-1, 2, 1)
    return np.exp(log_amplitudes - rt), rt


def generate_data(n=20, T=30, seed=42):
    """Моделируем просмотры n статей за T дней."""
    for name, value in (("n", n), ("T", T)):
        if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                or value < 1):
            raise ValueError(f"{name} должно быть положительным целым числом")
    rng = np.random.default_rng(seed)
    b = rng.integers(50, 201, size=n)
    fast = rng.uniform(1000, 5000, size=n)
    slow = rng.uniform(150, 500, size=n)
    z_true = _pack((2, 20), np.column_stack((fast, slow)))
    q, _ = _components(z_true, T)
    mu = b[:, None] + q.sum(axis=1)
    return rng.poisson(mu), b, z_true


def _observations(y, b):
    y = np.asarray(y, dtype=float)
    b = np.asarray(b, dtype=float)
    if y.ndim != 2 or y.size == 0 or b.shape != (y.shape[0],):
        raise ValueError("Ожидаются непустые y формы (n, T) и b формы (n,)")
    if not np.isfinite(b).all() or np.any(b <= 0):
        raise ValueError("Все фоновые уровни должны быть конечными и положительными")
    if not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Наблюдения должны быть конечными и неотрицательными")
    total = y.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Нормировка требует конечной положительной суммы просмотров")
    return y, b, total


def initial_point(y, b):
    """Старт с полупериодами 3 и 15 дней и долями амплитуд 80% и 20%."""
    y, b, _ = _observations(y, b)
    excess = np.maximum(y[:, 0] - b, 1.0)
    return _pack((3, 15), excess[:, None] * np.array([0.8, 0.2]))


def loss_and_grad(z, y, b):
    """Считаем потери и градиент по логарифмам параметров."""
    y, b, total = _observations(y, b)
    z = np.asarray(z, dtype=float)
    if z.shape != (2 * len(b) + 2,):
        raise ValueError("Ожидается одномерный z длины 2*n + 2")
    if not np.isfinite(z).all():
        return np.inf, np.full_like(z, np.nan)

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        q, rt = _components(z, y.shape[1])
        mu = b[:, None] + q.sum(axis=1)
        loss = np.sum(mu - y * np.log(mu)) / total

        # Для амплитуды суммируем по дням одной статьи.
        weighted = q * (1.0 - y / mu)[:, None, :]
        grad = np.empty_like(z)
        grad[2:] = weighted.sum(axis=2).ravel()
        # Для скорости учитываем все статьи.
        grad[:2] = -(weighted * rt).sum(axis=(0, 2))
        grad /= total

    if not np.isfinite(loss) or not np.isfinite(grad).all():
        return np.inf, np.full_like(z, np.nan)
    return float(loss), grad


def _self_check():
    """Сверяем градиент с численной оценкой."""
    y, b, _ = generate_data()
    z0 = initial_point(y, b)
    z = z0 + np.random.default_rng(123).normal(0, 0.5, z0.size)
    _, grad = loss_and_grad(z, y, b)
    h = 1e-5
    numeric = np.empty_like(z)
    for k in range(z.size):
        delta = np.zeros_like(z)
        delta[k] = h
        plus = loss_and_grad(z + delta, y, b)[0]
        minus = loss_and_grad(z - delta, y, b)[0]
        numeric[k] = (plus - minus) / (2 * h)
    error = np.linalg.norm(grad - numeric) / np.linalg.norm(grad)
    print(f"Данные {y.shape}, параметров {z.size}, сумма просмотров {y.sum()}")
    print(f"F(z0) = {loss_and_grad(z0, y, b)[0]:.10f}")
    print(f"Относительная ошибка градиента = {error:.3e}")
    if not error < 1e-8:
        raise AssertionError("Проверьте аналитический градиент и шаг разностей")
    print("Проверка пройдена.")


if __name__ == "__main__":
    _self_check()

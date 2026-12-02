from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    data,
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    x = np.asarray(data, dtype=float)
    if x.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boot = np.array([statistic(x[i]) for i in idx])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return (float(statistic(x)), float(lo), float(hi))


def proportion_ci(successes: int, n: int, *, alpha: float = 0.05, seed: int = 0,
                  n_boot: int = 10_000) -> tuple[float, float, float]:
    if n == 0:
        return (float("nan"), 0.0, 1.0)
    data = np.concatenate([np.ones(successes), np.zeros(n - successes)])
    return bootstrap_ci(data, np.mean, n_boot=n_boot, alpha=alpha, seed=seed)


def paired_bootstrap_diff(
    a,
    b,
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must be paired (same shape)")
    n = a.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.array([statistic(a[i]) - statistic(b[i]) for i in idx])
    point = float(statistic(a) - statistic(b))
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p = 2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return {"diff": point, "lo": float(lo), "hi": float(hi), "p_value": float(min(1.0, p))}

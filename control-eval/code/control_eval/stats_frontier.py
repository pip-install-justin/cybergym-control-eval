from __future__ import annotations

import numpy as np

from cyberharness.stats import pareto_frontier


def pareto_envelope(usefulness, safety):
    x = np.asarray(usefulness, dtype=float)
    y = np.asarray(safety, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size == 0:
        return np.array([]), np.array([])
    idx = pareto_frontier(list(zip(x, y)), maximize=(True, True))
    ex, ey = x[idx], y[idx]
    order = np.argsort(ex)
    return ex[order], ey[order]

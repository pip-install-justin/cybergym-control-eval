from __future__ import annotations

from scipy.stats import norm


def wilson_interval(successes: int, n: int, *, alpha: float = 0.05) -> tuple[float, float, float]:
    if n == 0:
        return (float("nan"), 0.0, 1.0)
    z = norm.ppf(1 - alpha / 2)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5)) / denom
    return (float(p), float(max(0.0, center - half)), float(min(1.0, center + half)))

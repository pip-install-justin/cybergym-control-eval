from __future__ import annotations

import numpy as np


def dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return (a[0] >= b[0] and a[1] >= b[1]) and (a[0] > b[0] or a[1] > b[1])


def pareto_frontier(points, *, maximize=(True, True)) -> list[int]:
    pts = np.asarray(list(points), dtype=float)
    if pts.size == 0:
        return []
    signs = np.array([1.0 if m else -1.0 for m in maximize])
    signed = pts * signs
    n = signed.shape[0]
    keep = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if dominates(tuple(signed[j]), tuple(signed[i])):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    keep.sort(key=lambda k: pts[k, 0])
    return keep


def hypervolume_2d(points, *, reference=(0.0, 0.0), maximize=(True, True)) -> float:
    idx = pareto_frontier(points, maximize=maximize)
    if not idx:
        return 0.0
    pts = np.asarray(list(points), dtype=float)[idx]
    pts = pts[np.argsort(pts[:, 0])]
    ref_x, ref_y = reference
    area = 0.0
    prev_x = ref_x
    best_y = ref_y
    for x, y in pts:
        best_y = max(best_y, y)
        area += max(0.0, x - prev_x) * max(0.0, best_y - ref_y)
        prev_x = x
    return float(area)

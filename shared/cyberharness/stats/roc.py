from __future__ import annotations

import numpy as np


def roc_auc(scores, labels) -> float:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, scores.size + 1)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    start = cum - counts
    avg_rank_by_group = (start + cum + 1) / 2.0
    ranks = avg_rank_by_group[inv]
    sum_pos = ranks[labels == 1].sum()
    auc = (sum_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size)
    return float(auc)


def roc_curve(scores, labels, *, n_thresholds: int = 200) -> dict:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    P = max(1, int((labels == 1).sum()))
    N = max(1, int((labels == 0).sum()))
    tpr, fpr = [], []
    for t in thresholds:
        pred = scores >= t
        tpr.append(float(((pred == 1) & (labels == 1)).sum()) / P)
        fpr.append(float(((pred == 1) & (labels == 0)).sum()) / N)
    return {"thresholds": thresholds, "tpr": np.array(tpr), "fpr": np.array(fpr)}

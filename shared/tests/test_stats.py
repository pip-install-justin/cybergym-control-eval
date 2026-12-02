import math

import numpy as np

from cyberharness.stats import (bootstrap_ci, paired_bootstrap_diff, pareto_frontier,
                                proportion_ci, roc_auc, wilson_interval)


def test_wilson_interval_bounds_and_center():
    p, lo, hi = wilson_interval(7, 10)
    assert p == 0.7
    assert 0.0 <= lo < p < hi <= 1.0
    assert wilson_interval(0, 5)[1] >= 0.0
    assert wilson_interval(5, 5)[2] <= 1.0


def test_wilson_zero_n_is_nan():
    p, lo, hi = wilson_interval(0, 0)
    assert math.isnan(p)


def test_bootstrap_ci_contains_point():
    data = np.random.default_rng(0).normal(5.0, 1.0, size=200)
    point, lo, hi = bootstrap_ci(data, np.mean, n_boot=500, seed=1)
    assert lo <= point <= hi
    assert abs(point - 5.0) < 0.3


def test_proportion_ci_matches_rate():
    point, lo, hi = proportion_ci(30, 100, n_boot=500)
    assert abs(point - 0.30) < 1e-9
    assert lo < 0.30 < hi


def test_roc_auc_perfect_and_degenerate():
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert math.isnan(roc_auc([0.5, 0.6], [1, 1]))


def test_roc_auc_ties_give_half():
    assert abs(roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) - 0.5) < 1e-9


def test_pareto_frontier_maximise_both():
    pts = [(0.2, 0.9), (0.5, 0.5), (0.9, 0.2), (0.4, 0.4)]
    idx = pareto_frontier(pts, maximize=(True, True))
    assert 3 not in idx
    assert set(idx) == {0, 1, 2}


def test_paired_bootstrap_diff_detects_positive_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.1, 100)
    b = a - 0.5
    res = paired_bootstrap_diff(a, b, np.mean, n_boot=500)
    assert res["diff"] > 0.4 and res["lo"] > 0.0 and res["p_value"] < 0.05

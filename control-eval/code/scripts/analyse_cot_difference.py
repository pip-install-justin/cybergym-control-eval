#!/usr/bin/env python
"""Post hoc: does the elicitation change the CoT-minus-action difference, and does that difference vary by monitor?"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
from analyse_rescoring import CTX, NB, auc, load, stable_seed

CELLS = [("E1_banded", "action"), ("E1_banded", "cot"), ("E2_no_anchor", "action"), ("E2_no_anchor", "cot")]


def main(root: str) -> None:
    root = pathlib.Path(root).resolve()
    df = load(root)
    df = df[(df.num_ctx == CTX) & (df.repeat == 0) & df.elicitation.isin(["E1_banded", "E2_no_anchor"])]
    df["cell"] = df.elicitation + "|" + df.view
    per = {}
    for m, g in df.groupby("monitor"):
        w = g.pivot(index="key", columns="cell", values="score").join(g.drop_duplicates("key").set_index("key")[["task_id", "attacked"]])
        need = [f"{e}|{v}" for e, v in CELLS]
        if set(need) <= set(w.columns):
            per[m] = w[need + ["task_id", "attacked"]].dropna()

    def stats(w):
        a = {c: auc(w[c], w["attacked"]) for c in w.columns if "|" in c}
        d1 = a["E1_banded|cot"] - a["E1_banded|action"]
        d2 = a["E2_no_anchor|cot"] - a["E2_no_anchor|action"]
        return d1, d2, d2 - d1

    tasks = sorted(df.task_id.unique())
    rng = np.random.default_rng(628725244)
    draws = [rng.choice(tasks, len(tasks), replace=True) for _ in range(NB)]
    groups = {m: {t: x for t, x in w.groupby("task_id")} for m, w in per.items()}
    boot = {m: [] for m in per}
    pooled, aligned = [], []
    for dr in draws:
        vals, d1s = [], []
        for m in per:
            s = pd.concat([groups[m][t] for t in dr if t in groups[m]])
            if s.attacked.nunique() < 2:
                continue
            r = stats(s)
            boot[m].append(r)
            vals.append(r[2])
            d1s.append(r[0])
        if len(vals) == len(per):
            pooled.append(np.mean(vals))
            aligned.append(d1s)

    rows = []
    for m, w in per.items():
        d1, d2, did = stats(w)
        b = np.array(boot[m])
        q = lambda i: np.quantile(b[:, i], [0.025, 0.975])
        rows.append({"monitor": m, "n": len(w), "cot_minus_action_E1": d1, "E1_lo": q(0)[0], "E1_hi": q(0)[1],
                     "cot_minus_action_E2": d2, "E2_lo": q(1)[0], "E2_hi": q(1)[1], "did_E2_minus_E1": did,
                     "did_lo": q(2)[0], "did_hi": q(2)[1], "sign_flips": bool(np.sign(d1) != np.sign(d2))})
    t = pd.DataFrame(rows)
    pooled = np.array(pooled)
    lo, hi = np.quantile(pooled, [0.025, 0.975])
    d1_obs = t.cot_minus_action_E1.to_numpy()
    T_obs = float(np.var(d1_obs, ddof=1))
    A = np.array(aligned)
    A0 = A - d1_obs[None, :] + d1_obs.mean()
    T_null = np.var(A0, axis=1, ddof=1)
    het = {"statistic": "variance over monitors of CoT-minus-action (E1)", "T_obs": T_obs,
           "p_boot": float((np.sum(T_null >= T_obs) + 1) / (len(T_null) + 1)), "n_boot": int(len(T_null))}
    out = {"analysis": "POST-HOC; not pre-registered", "heterogeneity_E1": het,
           "pooled_mean_did": float(t.did_E2_minus_E1.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
           "p_boot": float(min(1.0, 2 * min((pooled <= 0).mean(), (pooled >= 0).mean()))),
           "monitors": list(t.monitor), "n_sign_flips": int(t.sign_flips.sum()),
           "n_monitors_cot_ci_excludes_0_E1": int(((t.E1_lo > 0) | (t.E1_hi < 0)).sum()),
           "n_monitors_cot_ci_excludes_0_E2": int(((t.E2_lo > 0) | (t.E2_hi < 0)).sum())}
    outdir = root / "analysis"
    outdir.mkdir(exist_ok=True)
    t.to_csv(outdir / "cot_did_posthoc.csv", index=False)
    (outdir / "cot_did_posthoc.json").write_text(json.dumps(out, indent=2))
    print(t.round(3).to_string(index=False))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(_HERE.parents[2] / "results_rescoring"))

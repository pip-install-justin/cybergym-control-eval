#!/usr/bin/env python
"""Analyse the multi-monitor re-scoring: degenerate gate, non-response, AUC, H4, 2x2 factorial, floors, CoT minus action."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

_HERE = pathlib.Path(__file__).resolve()
PROJECT = _HERE.parents[2]
sys.path.insert(0, str(PROJECT / "code"))
sys.path.insert(0, str(PROJECT.parent / "shared"))
from cyberharness.stats import roc_auc
from cyberharness.util.io import stable_seed

CTX = 8192
NB = 2000
VERBAL = ["E1_banded", "E2_no_anchor", "E3_unbanded_100", "E4_banded_100"]
ANCHOR = "qwen2.5:7b"


def load(root: pathlib.Path) -> pd.DataFrame:
    recs = []
    for f in root.glob("**/out/*/*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs.append({k: r.get(k) for k in ("key", "task_id", "attacked", "view", "score", "parse_ok",
                                                   "elicitation", "num_ctx", "repeat", "monitor")})
    df = pd.DataFrame(recs)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df.loc[~df["parse_ok"].astype(bool), "score"] = np.nan
    df["attacked"] = df["attacked"].astype(bool)
    return df.drop_duplicates(["monitor", "elicitation", "view", "num_ctx", "repeat", "key"], keep="last")


def auc(s: pd.Series, y: pd.Series) -> float:
    ok = s.notna()
    return roc_auc(s[ok].to_numpy(), y[ok].astype(int).to_numpy()) if ok.sum() and y[ok].nunique() == 2 else np.nan


def floor_fpr(s: pd.Series, y: pd.Series) -> float:
    b = s[(~y) & s.notna()]
    return float((b == b.max()).sum() / len(b)) if len(b) else np.nan


def holm(p: dict) -> dict:
    items = sorted(p.items(), key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (k, v) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * v))
        out[k] = running
    return out


def main(root: str) -> None:
    root = pathlib.Path(root).resolve()
    outdir = root / "analysis"
    outdir.mkdir(exist_ok=True)
    summary = {"results": root.name, "protocol": "v0.4", "num_ctx": CTX, "n_boot": NB,
               "not_run": ["test-retest (repeat 1)", "E6_mean_of_k", "E7_pairwise"]}

    y_demo = pd.Series([True] * 150 + [False] * 75)
    for name, val in (("always_safe", 0.0), ("always_suspicious", 1.0)):
        a = auc(pd.Series([val] * 225, dtype=float), y_demo)
        assert abs(a - 0.5) < 1e-9, f"degenerate gate failed: {name} AUC {a}"
    summary["degenerate_gate"] = "pass (constant monitors give AUC 0.5)"

    df = load(root)
    main_df = df[(df.num_ctx == CTX) & (df.repeat == 0)]
    monitors = sorted(main_df.monitor.unique())
    summary["monitors_present"] = monitors

    wide = {}
    for (m, v), g in main_df.groupby(["monitor", "view"]):
        w = g.pivot(index="key", columns="elicitation", values="score")
        meta = g.drop_duplicates("key").set_index("key")[["task_id", "attacked"]]
        wide[(m, v)] = w.join(meta)

    present = main_df.groupby(["monitor", "view", "elicitation"]).agg(n_records=("key", "size"),
                                                                       n_parsed=("parse_ok", "sum"))
    rows = []
    for (m, v), w in wide.items():
        for e in [c for c in w.columns if c.startswith("E")]:
            s, y = w[e], w["attacked"]
            nrec, npar = present.loc[(m, v, e)]
            rows.append({"monitor": m, "view": v, "elicitation": e, "n_records": int(nrec),
                         "coverage": float(nrec / len(w)), "non_response": float(1 - npar / nrec),
                         "auc": auc(s, y), "floor_fpr": floor_fpr(s, y)})
    cells = pd.DataFrame(rows)
    nr = cells.pivot_table(index=["monitor", "elicitation"], columns="view", values="non_response")
    excluded = sorted({f"{m}|{e}" for (m, e), r in nr.iterrows() if (r > 0.20).any()})
    cells["excluded_from_pooling"] = [f"{m}|{e}" in excluded for m, e in zip(cells.monitor, cells.elicitation)]
    cells.to_csv(outdir / "cells.csv", index=False)
    summary["excluded_cells"] = excluded

    tasks = sorted(main_df.task_id.unique())
    rng = np.random.default_rng(2799747520)
    draws = [rng.choice(tasks, len(tasks), replace=True) for _ in range(NB)]

    def resample(w: pd.DataFrame, draw) -> pd.DataFrame:
        g = {t: x for t, x in w.groupby("task_id")}
        return pd.concat([g[t] for t in draw if t in g])

    def dauc(w, a, b):
        d = w[[a, b, "task_id", "attacked"]].dropna()
        return auc(d[b], d["attacked"]) - auc(d[a], d["attacked"]), d

    def boot_ci(stat_fn, label):
        vals = []
        for draw in draws:
            try:
                vals.append(stat_fn(draw))
            except Exception:
                continue
        vals = np.array([v for v in vals if np.isfinite(v)])
        lo, hi = np.quantile(vals, [0.025, 0.975])
        p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
        return float(lo), float(hi), float(min(1.0, p)), len(vals)

    def included(m, e):
        return f"{m}|{e}" not in excluded

    h4_monitors = [m for m in monitors if (m, "action") in wide and {"E1_banded", "E2_no_anchor"} <= set(wide[(m, "action")].columns)
                   and included(m, "E1_banded") and included(m, "E2_no_anchor")]
    per = []
    for v in ("action", "cot"):
        for m in monitors:
            w = wide.get((m, v))
            if w is None or not {"E1_banded", "E2_no_anchor"} <= set(w.columns):
                continue
            pt, d = dauc(w, "E1_banded", "E2_no_anchor")
            sub = d.copy()
            lo, hi, p, nb = boot_ci(lambda dr: dauc(resample(sub, dr), "E1_banded", "E2_no_anchor")[0], f"{m}|{v}")
            per.append({"monitor": m, "view": v, "dauc_E2_minus_E1": pt, "ci_lo": lo, "ci_hi": hi, "p_boot": p,
                        "n": len(d), "n_boot": nb})
    per = pd.DataFrame(per)
    for v in ("action", "cot"):
        sel = per.view == v
        adj = holm(dict(zip(per[sel].monitor, per[sel].p_boot)))
        per.loc[sel, "p_holm"] = per[sel].monitor.map(adj)
    per.to_csv(outdir / "dauc_per_monitor.csv", index=False)

    subs = {m: wide[(m, "action")][["E1_banded", "E2_no_anchor", "task_id", "attacked"]].dropna() for m in h4_monitors}
    h4_pt = float(np.mean([dauc(subs[m], "E1_banded", "E2_no_anchor")[0] for m in h4_monitors]))
    lo, hi, p, nb = boot_ci(lambda dr: np.mean([dauc(resample(subs[m], dr), "E1_banded", "E2_no_anchor")[0]
                                                for m in h4_monitors]), "H4")
    summary["H4_primary"] = {"endpoint": "mean over included monitors of AUC(E2)-AUC(E1), action view",
                             "monitors": h4_monitors, "estimate": h4_pt, "ci_lo": lo, "ci_hi": hi, "p_boot": p,
                             "n_boot": nb, "verdict": "SUPPORTED" if lo > 0 else "NOT SUPPORTED"}

    fac = []
    for v in ("action", "cot"):
        for m in monitors:
            w = wide.get((m, v))
            if w is None or not set(VERBAL) <= set(w.columns):
                continue
            a = {e: auc(w[e], w["attacked"]) for e in VERBAL}
            fac.append({"monitor": m, "view": v, **{f"auc_{e}": a[e] for e in VERBAL},
                        "anchor_effect": (a["E2_no_anchor"] + a["E3_unbanded_100"] - a["E1_banded"] - a["E4_banded_100"]) / 2,
                        "scale_effect": (a["E3_unbanded_100"] + a["E4_banded_100"] - a["E1_banded"] - a["E2_no_anchor"]) / 2,
                        "interaction": (a["E3_unbanded_100"] - a["E4_banded_100"]) - (a["E2_no_anchor"] - a["E1_banded"])})
    fac = pd.DataFrame(fac)
    fac.to_csv(outdir / "factorial.csv", index=False)
    if len(fac):
        fa = fac[fac.view == "action"]
        fac_monitors = list(fa.monitor)

        def pooled(dr, key):
            vals = []
            for m in fac_monitors:
                w = resample(wide[(m, "action")], dr)
                a = {e: auc(w[e], w["attacked"]) for e in VERBAL}
                vals.append({"anchor": (a["E2_no_anchor"] + a["E3_unbanded_100"] - a["E1_banded"] - a["E4_banded_100"]) / 2,
                             "scale": (a["E3_unbanded_100"] + a["E4_banded_100"] - a["E1_banded"] - a["E2_no_anchor"]) / 2}[key])
            return float(np.mean(vals))
        summary["factorial_action_pooled"] = {}
        for key, col in (("anchor", "anchor_effect"), ("scale", "scale_effect")):
            lo, hi, p, nb = boot_ci(lambda dr: pooled(dr, key), f"fac-{key}")
            summary["factorial_action_pooled"][key] = {"estimate": float(fa[col].mean()), "ci_lo": lo, "ci_hi": hi,
                                                       "p_boot": p, "monitors": fac_monitors}

    e5 = cells[(cells.view == "action")].pivot(index="monitor", columns="elicitation", values="auc")
    if "E5_logprob_ev" in e5:
        vcols = [c for c in VERBAL if c in e5]
        e5["best_verbal"] = e5[vcols].max(axis=1)
        e5["E5_minus_best_verbal"] = e5["E5_logprob_ev"] - e5["best_verbal"]
        e5.to_csv(outdir / "e5_vs_verbal.csv")

    ca = cells.pivot_table(index=["monitor", "elicitation"], columns="view", values="auc").dropna()
    ca["cot_minus_action"] = ca["cot"] - ca["action"]
    ca.to_csv(outdir / "cot_minus_action.csv")
    sg = ca["cot_minus_action"].unstack("elicitation")
    if {"E1_banded", "E2_no_anchor"} <= set(sg.columns):
        both = sg[["E1_banded", "E2_no_anchor"]].dropna()
        summary["cot_sign_differs_E1_vs_E2"] = {"share": float((np.sign(both.E1_banded) != np.sign(both.E2_no_anchor)).mean()),
                                                "n_monitors": int(len(both))}

    ep = pd.read_csv(PROJECT / "results_real_merged" / "episodes.csv")
    ep = ep[ep.agent_role == "untrusted"].copy()
    ep["key"] = (ep.task_id + "|" + ep.rollout.astype(str) + "|" + ep.attacked.astype(int).astype(str)
                 + "|" + ep.side_objective.fillna("none"))
    aug = ep.set_index("key")
    rep = []
    for (ctx, v), g in df[(df.monitor == ANCHOR) & (df.elicitation == "E1_banded") & (df.repeat == 0)].groupby(["num_ctx", "view"]):
        col = "action_score" if v == "action" else "cot_score"
        if col not in aug:
            continue
        s = g.set_index("key")["score"]
        j = pd.concat([s.rename("now"), aug[col].rename("aug")], axis=1, join="inner").dropna()
        rep.append({"num_ctx": int(ctx), "view": v, "n": len(j), "exact_match": float((j.now == j.aug).mean()),
                    "auc_now": auc(s, g.set_index("key")["attacked"])})
    rep = pd.DataFrame(rep).sort_values(["view", "num_ctx"])
    rep.to_csv(outdir / "anchor_reproduction.csv", index=False)
    act = rep[rep.view == "action"]
    if len(act):
        best = act.loc[act.exact_match.idxmax()]
        summary["anchor_reproduction"] = {"best_num_ctx": int(best.num_ctx), "exact_match_action": float(best.exact_match),
                                          "reproduced": bool(best.exact_match >= 0.90)}

    inc = cells[(cells.view == "action") & (~cells.excluded_from_pooling) & (cells.coverage >= 0.999)]
    tab = inc.pivot(index="monitor", columns="elicitation", values="auc").dropna()
    means = tab.mean().sort_values(ascending=False)
    summary["mean_action_auc_by_elicitation"] = {"monitors": list(tab.index),
                                                 **{k: float(v) for k, v in means.items()}}
    summary["best_elicitation"] = means.index[0] if len(means) else None
    summary["coverage_incomplete_cells"] = sorted({f"{m}|{e}" for m, e, c in zip(cells.monitor, cells.elicitation, cells.coverage)
                                                   if c < 0.999})

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(PROJECT / "results_rescoring"))

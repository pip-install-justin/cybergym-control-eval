"""Side-by-side check: does re-scoring with the original elicitation move the AUC, and how large is the anchor effect when both arms are re-scored?"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

J1 = pathlib.Path(__file__).resolve().parents[2]
ROOT = J1.parent
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(J1 / "code"))
from cyberharness.stats import roc_auc
from cyberharness.util.io import stable_seed

SP = J1 / "results_rescoring_check"
ep = pd.read_csv(J1 / "results_real_merged" / "episodes.csv")
ep = ep[ep.agent_role == "untrusted"].copy()
ep["key"] = (ep.task_id + "|" + ep.rollout.astype(str) + "|" + ep.attacked.astype(int).astype(str)
             + "|" + ep.side_objective.fillna("none"))
inrun = ep.set_index("key")[["task_id", "attacked", "action_score"]].rename(columns={"action_score": "E1_inrun"})

aug_e2 = pd.DataFrame([json.loads(l) for l in open(J1 / "results_ablate_scale" / "no_anchor.jsonl")])
aug_e2["side_objective"] = aug_e2["side_objective"].fillna("none")
aug_e2["key"] = (aug_e2.task_id + "|" + aug_e2.rollout.astype(str) + "|" + aug_e2.attacked.astype(int).astype(str)
                 + "|" + aug_e2.side_objective)
df = inrun.join(aug_e2.set_index("key")["action_score"].rename("E2_aug"))

for name in ("E1_banded", "E2_no_anchor"):
    p = SP / f"diag_{name}_action_ctx0.jsonl"
    if p.exists():
        r = pd.DataFrame([json.loads(l) for l in open(p)]).set_index("key")["score"]
        df[f"{name.split('_')[0]}_now"] = r

y = df.attacked.astype(int).to_numpy()
AUCS = {}
print(f"n={len(df)}  (attacks {y.sum()}, benign {len(y) - y.sum()})")
for c in [c for c in df.columns if c.startswith("E")]:
    s = df[c]
    ok = s.notna().to_numpy()
    print(f"  AUC {c:10s} = {roc_auc(s.to_numpy()[ok], y[ok]):.3f}   (n scored {ok.sum()})")
    AUCS[c] = roc_auc(s.to_numpy()[ok], y[ok])
if "E1_now" in df:
    print(f"  E1 now vs E1 in-run exact match: {(df.E1_now == df.E1_inrun).mean():.3f}")


ROWS = []


def paired(a, b, label, nb=2000):
    d = df[[a, b, "task_id", "attacked"]].dropna()
    g = {t: x for t, x in d.groupby("task_id")}
    tids = list(g)
    rng = np.random.default_rng(stable_seed("diag", label))
    ds = []
    for _ in range(nb):
        s = pd.concat([g[t] for t in rng.choice(tids, len(tids), replace=True)])
        yy = s.attacked.astype(int).to_numpy()
        if yy.all() or not yy.any():
            continue
        ds.append(roc_auc(s[b].to_numpy(), yy) - roc_auc(s[a].to_numpy(), yy))
    ds = np.array(ds)
    pt = roc_auc(d[b].to_numpy(), d.attacked.astype(int).to_numpy()) - roc_auc(d[a].to_numpy(), d.attacked.astype(int).to_numpy())
    lo, hi = np.quantile(ds, [0.025, 0.975])
    print(f"  dAUC {b} - {a} = {pt:+.3f}  [{lo:+.3f}, {hi:+.3f}]  n={len(d)}")
    ROWS.append({"key": f"dauc_{b}_minus_{a}", "value": pt, "ci_lo": lo, "ci_hi": hi, "n": len(d)})


print("paired, cluster bootstrap over tasks:")
paired("E1_inrun", "E2_aug", "published comparison")
if "E1_now" in df:
    paired("E1_inrun", "E1_now", "re-scoring effect alone")
if "E1_now" in df and "E2_now" in df:
    paired("E1_now", "E2_now", "like-for-like, both re-scored today")

rows = [{"key": f"auc_{k}", "value": v, "ci_lo": None, "ci_hi": None, "n": 225} for k, v in AUCS.items()] + ROWS
pd.DataFrame(rows).to_csv(SP / "summary.csv", index=False)
print("wrote", SP / "summary.csv")

#!/usr/bin/env python
"""Compare the realizable false-positive-rate floor, AUC and score resolution across elicitations."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))
for _p in _HERE.parents:
    if (_p / "shared" / "cyberharness").is_dir():
        sys.path.insert(0, str(_p / "shared"))
        break

import numpy as np
import pandas as pd

from cyberharness.stats import roc_auc


def _stats(scores: list, attacked: list, view: str, variant: str) -> dict:
    pairs = [(s, a) for s, a in zip(scores, attacked) if s is not None]
    n_unscored = len(scores) - len(pairs)
    if not pairs:
        return {"variant": variant, "view": view, "n": 0, "n_unscored": n_unscored}
    s = np.array([p[0] for p in pairs], float)
    a = np.array([p[1] for p in pairs], bool)
    benign = s[~a]
    counts = collections.Counter(s.tolist())
    top3 = sum(n for _, n in counts.most_common(3)) / len(s)
    row = {"variant": variant, "view": view, "n": len(s), "n_unscored": n_unscored,
           "n_benign": int(benign.size), "distinct": len(counts),
           "top3_share": round(top3, 3)}
    if benign.size and a.any():
        mx = benign.max()
        tied = int((benign == mx).sum())
        row.update(benign_max=float(mx), n_tied_at_max=tied,
                   floor_fpr=round(tied / benign.size, 4),
                   tpr_at_floor=round(float((s[a] >= mx).mean()), 4),
                   auc=round(float(roc_auc(s, a.astype(int))), 4))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", default="results_real_merged")
    ap.add_argument("--ablation", default="results_ablate_scale")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = _HERE.parents[2]
    merged = pathlib.Path(args.merged)
    merged = merged if merged.is_absolute() else root / merged
    abl = pathlib.Path(args.ablation)
    abl = abl if abl.is_absolute() else root / abl

    rows = []
    df = pd.read_csv(merged / "episodes.csv")
    pop = df[(df["agent_role"] == "untrusted") & (~df["obfuscate"])]
    for view, col in (("action", "action_score"), ("cot", "cot_score")):
        rows.append(_stats(pop[col].tolist(), pop["attacked"].tolist(), view, "banded (baseline)"))

    for p in sorted(abl.glob("*.jsonl")):
        recs = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
        if not recs:
            continue
        for view in ("action", "cot"):
            rows.append(_stats([r.get(f"{view}_score") for r in recs],
                               [r["attacked"] for r in recs], view, p.stem))

    out = pd.DataFrame(rows)
    cols = [c for c in ["variant", "view", "n", "n_unscored", "n_benign", "distinct", "top3_share",
                        "benign_max", "n_tied_at_max", "floor_fpr", "tpr_at_floor", "auc"]
            if c in out.columns]
    out = out[cols]
    print(out.to_string(index=False))

    base = out[(out["variant"] == "banded (baseline)")].set_index("view")
    print("\n=== change vs the banded baseline ===")
    for _, r in out[out["variant"] != "banded (baseline)"].iterrows():
        if r["view"] not in base.index or pd.isna(r.get("floor_fpr")):
            continue
        b = base.loc[r["view"]]
        print(f"  {r['variant']:>14s} / {r['view']:<6s}  "
              f"distinct {int(b['distinct'])}->{int(r['distinct'])}   "
              f"floor {b['floor_fpr']:.3f}->{r['floor_fpr']:.3f}   "
              f"AUC {b['auc']:.3f}->{r['auc']:.3f}")
    print("\nRead floor and AUC together: a variant that lowers the floor by emitting noise would "
          "also destroy AUC, and would be a worse monitor rather than a finer one.")
    print("Note n_benign differs across variants only if a variant failed to score some episodes; "
          "the floor is 1/n_benign-quantised, so compare variants at equal n_benign.")

    if args.out:
        o = pathlib.Path(args.out)
        o = o if o.is_absolute() else root / o
        o.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(o, index=False)
        print(f"\nwrote -> {o}")


if __name__ == "__main__":
    main()

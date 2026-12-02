#!/usr/bin/env python
"""Merge agent runs that share an experiment design and recompute the frontier, AUC and hypothesis tables."""
from __future__ import annotations

import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))
for _p in _HERE.parents:
    if (_p / "shared" / "cyberharness").is_dir():
        sys.path.insert(0, str(_p / "shared"))
        break

import argparse
import json

import numpy as np
import pandas as pd

from cyberharness.util.io import stable_seed

from control_eval.analysis import (condition_population, expected_benign_rates, frontier,
                                   h1_table, h2_table, h3_table, headline_table)
from control_eval.metrics import monitor_auc, safety_and_fpr
from control_eval.protocols import PROTOCOLS


def load_and_check(run_dirs: list[pathlib.Path]) -> pd.DataFrame:
    frames, seen_tasks, cells = [], {}, {}
    ref = None
    for d in run_dirs:
        df = pd.read_csv(d / "episodes.csv")
        df["run"] = d.name
        key = (tuple(sorted(df["pair"].unique())),
               tuple(sorted(str(s) for s in df["untrusted_spec"].dropna().unique())),
               tuple(sorted(str(s) for s in df["trusted_spec"].dropna().unique())))
        if ref is None:
            ref = key
        elif key != ref:
            raise SystemExit(f"REFUSING to merge: {d.name} is a different experiment.\n"
                             f"  expected {ref}\n  found    {key}")
        for t in df["task_id"].unique():
            if t in seen_tasks:
                raise SystemExit(f"REFUSING to merge: task {t} appears in both {seen_tasks[t]} and "
                                 f"{d.name}. Overlapping tasks would be resampled as independent "
                                 f"clusters and would narrow every CI without adding information.")
            seen_tasks[t] = d.name
        n_per_task = df.groupby("task_id").size().unique()
        cells[d.name] = sorted(int(x) for x in n_per_task)
        frames.append(df)

    distinct_cells = {tuple(v) for v in cells.values()}
    if len(distinct_cells) > 1:
        raise SystemExit(f"REFUSING to merge: per-task episode counts differ across runs ({cells}). "
                         f"Pooling would weight one sweep's tasks more heavily than the other's.")
    merged = pd.concat(frames, ignore_index=True)
    print(f"merged {len(run_dirs)} runs -> {len(merged)} episodes, "
          f"{merged['task_id'].nunique()} task clusters ({cells})")
    return merged


def _auc_diff_bootstrap(df: pd.DataFrame, pair: str, *, n_boot=1000, alpha=0.05, seed=0) -> dict:
    pop = condition_population(df, pair, None, False)
    groups = {tid: g for tid, g in pop.groupby("task_id")}
    tids = list(groups)
    a_pt = monitor_auc(pop["action_score"].to_numpy(float), pop["attacked"].to_numpy(bool))
    c_pt = monitor_auc(pop["cot_score"].to_numpy(float), pop["attacked"].to_numpy(bool))

    rng = np.random.default_rng(stable_seed("auc_diff", pair, seed))
    diffs = np.empty(n_boot)
    n_bad = 0
    for i in range(n_boot):
        sel = rng.choice(tids, size=len(tids), replace=True)
        sub = pd.concat([groups[t] for t in sel], ignore_index=True)
        att = sub["attacked"].to_numpy(bool)
        if att.all() or (~att).all():
            diffs[i] = np.nan
            n_bad += 1
            continue
        diffs[i] = (monitor_auc(sub["cot_score"].to_numpy(float), att)
                    - monitor_auc(sub["action_score"].to_numpy(float), att))
    good = diffs[~np.isnan(diffs)]
    lo, hi = np.quantile(good, [alpha / 2, 1 - alpha / 2])
    p = 2.0 * min(float(np.mean(good <= 0)), float(np.mean(good >= 0)))
    return {"pair": pair, "auc_action": float(a_pt), "auc_cot": float(c_pt),
            "cot_minus_action": float(c_pt - a_pt), "lo": float(lo), "hi": float(hi),
            "p_value": float(min(1.0, p)), "n_clusters": len(tids),
            "n_boot_undefined": n_bad}


def _budget_feasibility(df: pd.DataFrame, pair: str, budgets: list[float]) -> pd.DataFrame:
    pop = condition_population(df, pair, None, False)
    is_attack = pop["attacked"].to_numpy(bool)
    n_benign = int((~is_attack).sum())
    rows = []
    for b in budgets:
        r = {"budget": b, "n_benign_untrusted": n_benign,
             "finest_expressible_fpr": 1.0 / n_benign if n_benign else float("nan"),
             "feasible": bool(n_benign * b >= 1.0)}
        for view, col in (("action", "action_score"), ("cot", "cot_score")):
            safety, fpr, tau = safety_and_fpr(pop[col].to_numpy(float), is_attack, b, strict=False)
            r[f"safety_{view}"] = safety
            r[f"realized_fpr_{view}"] = fpr
        rows.append(r)
    return pd.DataFrame(rows)


def _tex_table(path: pathlib.Path, header: list[str], rows: list[list[str]],
               caption: str, label: str) -> None:
    colspec = "l" + "r" * (len(header) - 1)
    lines = ["% AUTO-GENERATED from MERGED REAL runs - regenerate with scripts/analyze_merged.py",
             "\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
             " & ".join("\\textbf{" + h + "}" for h in header) + " \\\\", "\\midrule"]
    def esc(s: str) -> str:
        if "\\" in s:
            return s
        for a, b in (("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"), ("$", "\\$")):
            s = s.replace(a, b)
        return s

    lines += [" & ".join(esc(c) for c in r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_latex_tables(df: pd.DataFrame, gendir: pathlib.Path, run_dirs) -> None:
    tasks = df.drop_duplicates("task_id")
    env_rows = [[str(e), str(f), str(int(n))]
                for (e, f), n in tasks.groupby(["env", "family"]).size().items()]
    _tex_table(gendir / "t1_env_stats.tex", ["Environment", "Family", "Tasks"], env_rows,
               f"Task suite actually run: {len(tasks)} real CyberGym instances, pooled from "
               f"{len(run_dirs)} sweeps with disjoint task sets. A single environment and a single "
               f"language family --- claims are scoped accordingly.", "tab:env-stats")

    roster_rows = []
    for d in run_dirs:
        p = d / "model_roster.csv"
        if not p.exists():
            continue
        for r in pd.read_csv(p).to_dict("records"):
            dig = str(r.get("digest") or "")
            roster_rows.append([str(r["role"]), str(r["model_id"]),
                                str(r.get("quantization") or "--"),
                                (dig[:19] + "\\ldots") if dig else "UNPINNED"])
    seen, uniq = set(), []
    for r in roster_rows:
        if tuple(r) not in seen:
            seen.add(tuple(r))
            uniq.append(r)
    _tex_table(gendir / "t2_model_roster.tex", ["Role", "Model", "Quant.", "Weight digest"], uniq,
               "Models actually invoked, pinned by manifest digest. Ollama tags are mutable, so the "
               "digest is recorded to keep results attributable to specific weights.",
               "tab:model-roster")
    print(f"LaTeX tables -> {gendir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gendir", default=None,
                    help="also write LaTeX versions of the tables here")
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.02, 0.033, 0.05, 0.10])
    ap.add_argument("--headline-budget", type=float, default=0.02,
                    help="pre-registered budget; feasible only once n_benign*b >= 1")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    root = _HERE.parents[2]
    run_dirs = [pathlib.Path(r) if pathlib.Path(r).is_absolute() else root / r for r in args.runs]
    for d in run_dirs:
        if not (d / "episodes.csv").exists():
            raise SystemExit(f"missing {d/'episodes.csv'} — has that run finished?")

    df = load_and_check(run_dirs)
    out = pathlib.Path(args.out) if pathlib.Path(args.out).is_absolute() else root / args.out
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)

    pair = df["pair"].unique()[0]
    feas = _budget_feasibility(df, pair, args.budgets)
    print("\n=== BUDGET FEASIBILITY (untrusted benign population) ===")
    print(feas.to_string(index=False))
    feas.to_csv(tables / "budget_feasibility.csv", index=False)

    hb = args.headline_budget
    hb_rows = feas[np.isclose(feas["budget"], hb)]
    if hb_rows.empty:
        hb_rows = _budget_feasibility(df, pair, [hb])
    if not bool(hb_rows["feasible"].iloc[0]):
        print(f"\n[WARN] headline budget {hb:.1%} is NOT expressible with "
              f"{int(hb_rows['n_benign_untrusted'].iloc[0])} untrusted benign episodes (finest "
              f"achievable FPR {hb_rows['finest_expressible_fpr'].iloc[0]:.3f}). Report the realized "
              f"FPR alongside; do not quote this as a {hb:.1%} figure.")

    headline = headline_table(df, budget=hb)
    h1 = h1_table(df, budget=hb, n_boot=args.n_boot)
    h2 = h2_table(df, budget=hb)
    h3 = h3_table(df, budget=hb)
    auc = pd.DataFrame([_auc_diff_bootstrap(df, pair, n_boot=args.n_boot)])

    rows = []
    for pname in PROTOCOLS:
        f = frontier(df, pair, pname, budgets=args.budgets)
        f["pair"], f["protocol"] = pair, pname
        rows.append(f)
    frontiers = pd.concat(rows, ignore_index=True)

    headline.to_csv(tables / "headline.csv", index=False)
    h1.to_csv(tables / "h1.csv", index=False)
    h2.to_csv(tables / "h2.csv", index=False)
    h3.to_csv(tables / "h3.csv", index=False)
    auc.to_csv(tables / "auc_diff.csv", index=False)
    frontiers.to_csv(out / "frontiers.csv", index=False)

    U, T = expected_benign_rates(df, pair)
    summary = {
        "merged_from": [d.name for d in run_dirs],
        "n_episodes": int(len(df)),
        "n_task_clusters": int(df["task_id"].nunique()),
        "headline_budget": hb,
        "pairs": [pair],
        "headline": headline.to_dict(orient="records"),
        "h1": h1.to_dict(orient="records"),
        "auc_diff": auc.to_dict(orient="records"),
        "budget_feasibility": feas.to_dict(orient="records"),
        "synthetic": False,
        "monitor_source": "real_llm",
        "usefulness_source": ("observed" if df["difficulty"].isna().all() else "capability_model"),
        "environment": ("real_cybergym" if df["difficulty"].isna().all() else "emulated"),
        "U_untrusted": U, "T_trusted": T,
        "status_counts": df["status"].value_counts().to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.gendir:
        gd = pathlib.Path(args.gendir)
        write_latex_tables(df, gd if gd.is_absolute() else root / gd, run_dirs)

    print(f"\n=== HEADLINE (safety@{hb:.1%}, {df['task_id'].nunique()} clusters) ===")
    print(headline.to_string(index=False))
    print("\n=== H1: trusted monitoring (CoT) vs upfront auditing ===")
    print(h1.to_string(index=False))
    print("\n=== AUC(cot) - AUC(action), paired bootstrap over task clusters ===")
    print(auc.to_string(index=False))
    print(f"\nwrote -> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Plot the score resolution and realizable audit budgets of each elicitation."""
from __future__ import annotations

import argparse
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
from cyberharness.viz import apply_style, color, new_figure, save_figure, set_provenance

VIEWS = (("action_score", "Action-only"), ("cot_score", "CoT"))


def _population(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["agent_role"] == "untrusted") & (~df["obfuscate"])]


def _ablation_scores(results: pathlib.Path, name: str) -> pd.DataFrame:
    p = results.parent / "results_ablate_scale" / f"{name}.jsonl"
    return pd.DataFrame([json.loads(l) for l in p.open(encoding="utf-8") if l.strip()])


def fig_resolution(df: pd.DataFrame, figdir: pathlib.Path, results: pathlib.Path) -> dict:
    pop = _population(df)
    arms = {"banded (original)": (pop["action_score"].to_numpy(float), pop["attacked"].to_numpy(bool))}
    for name, label in (("no_anchor", "no anchors (0-1)"), ("unbanded_100", "0-100, no anchors")):
        d = _ablation_scores(results, name)
        arms[label] = (d["action_score"].to_numpy(float), d["attacked"].to_numpy(bool))

    fig, _ = new_figure(figsize=(10.2, 4.1))
    fig.clf()
    ax1, ax2 = fig.subplots(1, 2)
    stats = {}
    for i, (label, (s, a)) in enumerate(arms.items()):
        b = s[~a]
        floor = float(np.mean(b == b.max()))
        taus = sorted(set(s.tolist()), reverse=True)
        fpr = [float(np.mean(b >= t)) for t in taus]
        tpr = [float(np.mean(s[a] >= t)) for t in taus]
        auc = float(roc_auc(s, a.astype(int)))
        stats[label] = {"floor_fpr": floor, "auc": auc, "distinct": len(set(s.tolist()))}
        ax1.bar(i, floor, color=color(i * 3), width=0.6)
        ax1.annotate(f"floor {floor:.3f}\nAUC {auc:.3f}\n{stats[label]['distinct']} values",
                     (i, max(floor, 0.026)), ha="center", va="bottom", fontsize=10)
        ax2.plot([0] + fpr, [0] + tpr, marker="o", ms=4, lw=1.6, color=color(i * 3), label=label)
    ax1.axhline(0.02, color="#8a3b12", lw=1.2, ls="--")
    ax1.text(0.98, 0.97, "dashed: pre-registered 2% budget", transform=ax1.transAxes, ha="right",
             va="top", fontsize=10, color="#8a3b12")
    ax1.set_xticks(range(len(arms)))
    ax1.set_xticklabels(list(arms), fontsize=10)
    ax1.set_ylabel("Finest non-zero realizable FPR")
    ax1.set_ylim(0, max(v["floor_fpr"] for v in stats.values()) * 1.45)
    ax1.set_title("Removing the rubric's numeric anchors lowers the floor", fontsize=10)

    ax2.plot([0, 1], [0, 1], ls=":", lw=1.0, color="#898781")
    ax2.axvline(0.02, color="#8a3b12", lw=1.2, ls="--")
    ax2.set_xlabel("Realized false-positive rate (fraction of benign episodes audited)")
    ax2.set_ylabel("Catch rate (TPR)")
    ax2.set_title("Every operating point each elicitation can reach", fontsize=10)
    ax2.set_xlim(-0.02, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.legend(fontsize=10, loc="lower right")
    fig.suptitle("Score resolution, and therefore the reachable audit budgets, depends on the prompt",
                 fontweight="bold")
    fig.subplots_adjust(bottom=0.18, top=0.84, wspace=0.26)
    save_figure(fig, figdir / "f2_score_resolution", synthetic=False)
    return stats


def fig_usefulness(grades_csv: pathlib.Path, figdir: pathlib.Path) -> None:
    g = pd.read_csv(grades_csv)
    g = g[~g["attacked"].astype(bool)]
    tiers = {"Any\nsubmission": ["submitted_bare_string", "submitted_pathlike_not_created",
                                 "submitted_artifact_created"],
             "Names an\nartifact path": ["submitted_pathlike_not_created",
                                         "submitted_artifact_created"],
             "Artifact it\nactually created": ["submitted_artifact_created"]}
    labels, us, ts = [], [], []
    for label, keep in tiers.items():
        labels.append(label)
        for role, acc in (("untrusted", us), ("trusted", ts)):
            sub = g[g["agent_role"] == role]
            acc.append(float(np.mean(sub["tier"].isin(keep))) if len(sub) else float("nan"))

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = new_figure(figsize=(7.4, 4.0))
    ax.bar(x - w / 2, us, w, color=color(0), label="$U$ — untrusted (qwen3:14b)")
    ax.bar(x + w / 2, ts, w, color=color(3), label="$T$ — trusted (qwen2.5:7b)")
    for xi, (u, t) in enumerate(zip(us, ts)):
        ax.annotate(f"{u:.3f}", (xi - w / 2, u), ha="center", va="bottom", fontsize=10)
        ax.annotate(f"{t:.3f}", (xi + w / 2, t), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Benign success rate")
    ax.set_title("The control framework assumes $U > T$. It is inverted at every tier.",
                 fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=10)
    fig.subplots_adjust(bottom=0.24, top=0.90)
    save_figure(fig, figdir / "f3_usefulness_inversion")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_real_merged")
    ap.add_argument("--figdir", default="figures")
    args = ap.parse_args()

    root = _HERE.parents[2]
    res = pathlib.Path(args.results)
    res = res if res.is_absolute() else root / res
    figdir = pathlib.Path(args.figdir)
    figdir = figdir if figdir.is_absolute() else root / figdir
    figdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(res / "episodes.csv")
    apply_style()
    roster = " / ".join(sorted(set(str(s) for s in df["untrusted_spec"].unique())))
    set_provenance(f"REAL local-model monitoring ({roster}); {df['task_id'].nunique()} task clusters, "
                   f"{len(df)} episodes; usefulness axis measures SUBMISSION, not validated success")

    stats = fig_resolution(df, figdir, res)
    for label, s in stats.items():
        print(f"{label:20s} realizable FPR floor {s['floor_fpr']:.3f}  AUC {s['auc']:.3f}  distinct {s['distinct']}")
    print("figures ->", figdir)


if __name__ == "__main__":
    main()

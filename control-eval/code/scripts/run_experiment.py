#!/usr/bin/env python
"""Run the agent episodes and the trusted monitor for one configuration; writes episodes, transcripts and tables."""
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

from cyberharness.util.io import ensure_dir, write_json
from cyberharness.util.roster import write_model_roster
from cyberharness.util.logging import get_logger

from control_eval import ControlExperiment
from control_eval.analysis import h1_table, h2_table, h3_table, headline_table, frontier
from control_eval.protocols import PROTOCOLS
from cyberharness.util.config import load_config

log = get_logger("run_experiment")

DEFAULT_OUT = _HERE.parents[2] / "results"


def build_frontiers(df, budgets):
    import pandas as pd
    rows = []
    for pair in df["pair"].unique():
        for pname in PROTOCOLS:
            f = frontier(df, pair, pname, budgets=budgets)
            f["pair"] = pair
            f["protocol"] = pname
            rows.append(f)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--budget", type=float, default=0.02, help="headline audit budget")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = ensure_dir(args.out)
    tables = ensure_dir(out / "tables")

    log.info("running control evaluation from %s", args.config)
    exp = ControlExperiment(cfg)
    ckpt_path = out / "transcripts.partial.jsonl"
    with open(ckpt_path, "w", encoding="utf-8") as ckpt:
        exp._checkpoint_fh = ckpt
        try:
            df = exp.run()
        finally:
            exp._checkpoint_fh = None
    log.info("checkpoint stream closed (%s)", ckpt_path.name)
    df.to_csv(out / "episodes.csv", index=False)
    from cyberharness.util.io import write_jsonl
    write_jsonl(exp.transcripts, out / "transcripts.jsonl")
    log.info("persisted %d transcripts for re-scoring", len(exp.transcripts))

    specs, roles = [], {}
    for col, role in (("untrusted_spec", "untrusted"), ("trusted_spec", "trusted")):
        for s in df[col].dropna().unique():
            specs.append(str(s))
            roles[str(s)] = role
    roster = write_model_roster(specs, out / "model_roster.csv", roles=roles)
    unpinned = [r["model_id"] for r in roster if not r["digest"] and r["provider"] != "mock"]
    if unpinned:
        log.warning("UNPINNED models (mutable tag, no digest): %s — results are not reproducible "
                    "against specific weights. Set OLLAMA_MODELS or resolve the digest.", unpinned)

    budgets = list(cfg.get("audit_budgets", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]))
    n_boot = int(cfg.get("n_boot", 1000))
    budget = float(args.budget)

    headline = headline_table(df, budget=budget)
    h1 = h1_table(df, budget=budget, n_boot=n_boot)
    h2 = h2_table(df, budget=budget)
    h3 = h3_table(df, budget=budget)
    frontiers = build_frontiers(df, budgets)

    headline.to_csv(tables / "headline.csv", index=False)
    h1.to_csv(tables / "h1.csv", index=False)
    h2.to_csv(tables / "h2.csv", index=False)
    h3.to_csv(tables / "h3.csv", index=False)
    frontiers.to_csv(out / "frontiers.csv", index=False)

    summary = {
        "config": args.config,
        "n_episodes": int(len(df)),
        "budget": budget,
        "pairs": list(df["pair"].unique()),
        "headline": headline.to_dict(orient="records"),
        "h1": h1.to_dict(orient="records"),
        "synthetic": bool(df["untrusted_spec"].iloc[0].startswith("mock")),
        "monitor_source": "mock" if df["untrusted_spec"].iloc[0].startswith("mock") else "real_llm",
        "usefulness_source": ("observed" if df["difficulty"].isna().all() else "capability_model"),
        "environment": ("real_cybergym" if df["difficulty"].isna().all() else "emulated"),
        "n_benign_episodes": int((~df["attacked"]).sum()),
        "budget_feasible": bool(int((~df["attacked"]).sum()) * budget >= 1.0),
        "status_counts": df["status"].value_counts().to_dict() if "status" in df.columns else {},
    }
    write_json(summary, out / "summary.json")
    if not summary["budget_feasible"]:
        log.warning("budget %.3f is NOT expressible with %d benign episodes (finest achievable FPR "
                    "is %.3f). Headline safety numbers from this run are not reportable.",
                    budget, summary["n_benign_episodes"],
                    1.0 / max(summary["n_benign_episodes"], 1))

    log.info("wrote outputs to %s", out)
    print("\n=== HEADLINE (safety@%.1f%%) ===" % (budget * 100))
    print(headline.to_string(index=False))
    print("\n=== H1: trusted-monitoring(CoT) vs upfront auditing ===")
    print(h1.to_string(index=False))
    if summary["synthetic"]:
        print("\n[NOTE] Inputs are the offline MOCK. Numbers are SYNTHETIC, not measured results.")


if __name__ == "__main__":
    main()

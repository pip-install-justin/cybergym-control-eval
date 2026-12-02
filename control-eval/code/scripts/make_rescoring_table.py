#!/usr/bin/env python
"""Write the per-monitor re-scoring table (LaTeX) from the analysis outputs."""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

PROJECT = pathlib.Path(__file__).resolve().parents[2]
ORDER = ["qwen2.5:7b", "qwen2.5:14b", "qwen2.5:32b", "llama3.1:8b", "gemma3:12b", "gemma3:27b",
         "mistral-small:24b", "gpt-oss:20b"]


def f3(x: float, sign: bool = False) -> str:
    return (f"{x:+.3f}" if sign else f"{x:.3f}").replace("-", "$-$") if pd.notna(x) else "---"


def main(root: str) -> None:
    a = pathlib.Path(root).resolve() / "analysis"
    cells = pd.read_csv(a / "cells.csv")
    per = pd.read_csv(a / "dauc_per_monitor.csv")
    s = json.loads((a / "summary.json").read_text())
    act = cells[cells.view == "action"]
    auc = act.pivot(index="monitor", columns="elicitation", values="auc")
    flo = act.pivot(index="monitor", columns="elicitation", values="floor_fpr")
    pa = per[per.view == "action"].set_index("monitor")
    lines = [r"\begin{table}[t]", r"  \centering",
             r"  \caption{The anchor effect across eight open monitors (pre-registered E\_A, action view, the same 225"
             r" episodes; $n_{\text{benign}} = 75$). $\Delta$AUC is AUC(\texttt{no\_anchor}) $-$ AUC(\texttt{banded}) with a"
             r" paired cluster bootstrap over the 25 task clusters; $p$ is Holm-adjusted across monitors. The FPR floor is"
             r" the finest non-zero false-positive rate a threshold can realise (banded $\to$ no anchor). All scores at a fixed 8,192-token context;"
             r" at most one unparsed score per cell (excluded from that cell's AUC).}",
             r"  \label{tab:ea}", r"  \small", r"  \resizebox{\linewidth}{!}{%",
             r"  \begin{tabular}{lrrrrrr}", r"    \toprule",
             r"    \textbf{Monitor} & \textbf{AUC, banded} & \textbf{AUC, no anchor} & \textbf{$\Delta$AUC} &"
             r" \textbf{95\% CI} & \textbf{$p_{\text{Holm}}$} & \textbf{FPR floor} \\",
             r"    \midrule"]
    for m in ORDER:
        if m not in auc.index:
            continue
        r = pa.loc[m]
        lines.append(f"    \\texttt{{{m}}} & {f3(auc.loc[m, 'E1_banded'])} & {f3(auc.loc[m, 'E2_no_anchor'])} & "
                     f"{f3(r.dauc_E2_minus_E1, True)} & [{f3(r.ci_lo, True)}, {f3(r.ci_hi, True)}] & "
                     f"{r.p_holm:.3f} & {f3(flo.loc[m, 'E1_banded'])} $\\to$ {f3(flo.loc[m, 'E2_no_anchor'])} \\\\")
    h = s["H4_primary"]
    lines += [r"    \midrule",
              f"    \\textbf{{Mean (H4)}} & {f3(auc.loc[ORDER, 'E1_banded'].mean())} & {f3(auc.loc[ORDER, 'E2_no_anchor'].mean())} & "
              f"$\\mathbf{{{h['estimate']:+.3f}}}$ & [{f3(h['ci_lo'], True)}, {f3(h['ci_hi'], True)}] & "
              f"$<0.001$ & --- \\\\",
              r"    \bottomrule", r"  \end{tabular}}", r"\end{table}", ""]
    out = pathlib.Path(root) / "analysis" / "table_monitors.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(PROJECT / "results_rescoring"))

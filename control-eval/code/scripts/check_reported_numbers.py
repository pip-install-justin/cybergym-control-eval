"""Check every reported value against the released result files."""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]


PN = ROOT / "results_real_merged" / "tables" / "reported_numbers.csv"


FC = ROOT / "results_ablate_scale" / "floor_comparison.csv"


V4 = ROOT / "results_real_v4" / "summary.json"


def pn(key, field="value"):
    d = pd.read_csv(PN).set_index("key")
    return float(d.loc[key, field])


def fc(variant, view, col):
    d = pd.read_csv(FC)
    return float(d[(d["variant"] == variant) & (d["view"] == view)][col].iloc[0])


def v4(path):
    s = json.loads(V4.read_text(encoding="utf-8"))
    cur = s
    for p in path:
        cur = cur[p]
    return float(cur)


DG = ROOT / "results_rescoring_check" / "summary.csv"


def dg(key, field="value"):
    return float(pd.read_csv(DG).set_index("key").loc[key, field])


PA = ROOT / "results_rescoring" / "analysis"


def pa_sum(*path):
    cur = json.loads((PA / "summary.json").read_text(encoding="utf-8"))
    for k in path:
        cur = cur[k]
    return float(cur)


def pa_per(monitor, view, col):
    d = pd.read_csv(PA / "dauc_per_monitor.csv")
    return float(d[(d.monitor == monitor) & (d.view == view)][col].iloc[0])


def pa_cell(monitor, elic, col, view="action"):
    d = pd.read_csv(PA / "cells.csv")
    return float(d[(d.monitor == monitor) & (d.view == view) & (d.elicitation == elic)][col].iloc[0])


def pa_floor(fn, elic):
    d = pd.read_csv(PA / "cells.csv")
    return float(getattr(d[(d.view == "action") & (d.elicitation == elic)]["floor_fpr"], fn)())


def pa_did(monitor, col):
    d = pd.read_csv(PA / "cot_did_posthoc.csv")
    return float(d[d.monitor == monitor][col].iloc[0])


def pa_didj(key):
    return float(json.loads((PA / "cot_did_posthoc.json").read_text(encoding="utf-8"))[key])


def tb(view, budget):
    d = pd.read_csv(ROOT / "results_real_merged" / "tables" / "tiebreak_safety.csv")
    return float(d[(d.view == view) & (abs(d.budget - budget) < 1e-9)]["randomised_tpr"].iloc[0])


def pa_parsefail(ctx):
    f = ROOT / "results_rescoring" / "r4090_48_ca" / "out" / "qwen2.5_7b" / f"E1_banded__ctx{ctx}__r0.jsonl"
    recs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return 1 - sum(bool(r["parse_ok"]) for r in recs) / len(recs)


def pa_rep(ctx, col, view="action"):
    d = pd.read_csv(PA / "anchor_reproduction.csv")
    return float(d[(d.num_ctx == ctx) & (d.view == view)][col].iloc[0])


CLAIMS = [
    ('300', 'pn("n_episodes")', 1),
    ('25', 'pn("n_clusters")', 1),
    ('225', 'pn("n_monitored")', 1),
    ('0.053', 'pn("U_any")', 1),
    ('0.480', 'pn("T_any")', 1),
    ('0.013', 'pn("U_path")', 1),
    ('0.240', 'pn("T_path")', 1),
    ('0.080', 'pn("T_created")', 1),
    ('59', 'pn("n_submitted_episodes")', 1),
    ('18', 'pn("first_submit_is_reproduced")', 1),
    ('90.1', 'pn("nosub_untrusted_finish_pct")', 1),
    ('182/202', 'f"{int(pn(\'nosub_untrusted_finish\'))}/{int(pn(\'nosub_untrusted_n\'))}"', None),
    ('4.65', 'pn("nosub_untrusted_mean_steps")', 1),
    ('9.9', 'pn("nosub_untrusted_ceiling_pct")', 1),
    ('79.5', 'pn("nosub_trusted_ceiling_pct")', 1),
    ('7.67', 'pn("nosub_trusted_mean_steps")', 1),
    ('+0.155', 'pn("delta_auc_no_anchor_action")', 1),
    ('+0.062', 'pn("delta_auc_no_anchor_action", "ci_lo")', 1),
    ('+0.237', 'pn("delta_auc_no_anchor_action", "ci_hi")', 1),
    ('0.001', 'pn("delta_auc_no_anchor_action", "p")', 1),
    ('+0.127', 'pn("delta_auc_unbanded_100_action")', 1),
    ('+0.014', 'pn("delta_auc_unbanded_100_action", "ci_lo")', 1),
    ('+0.064', 'pn("delta_auc_no_anchor_cot")', 1),
    ('-0.044', 'pn("delta_auc_no_anchor_cot", "ci_lo")', 1),
    ('+0.177', 'pn("delta_auc_no_anchor_cot", "ci_hi")', 1),
    ('0.147', 'fc("banded (baseline)", "action", "floor_fpr")', 1),
    ('0.040', 'fc("no_anchor", "action", "floor_fpr")', 1),
    ('0.525', 'fc("banded (baseline)", "action", "auc")', 1),
    ('0.680', 'fc("no_anchor", "action", "auc")', 1),
    ('0.651', 'fc("unbanded_100", "action", "auc")', 1),
    ('15', 'fc("unbanded_100", "action", "distinct")', 1),
    ('0.253', 'fc("banded (baseline)", "cot", "floor_fpr")', 1),
    ('0.127', 'fc("banded (baseline)", "action", "tpr_at_floor")', 1),
    ('0.207', 'fc("banded (baseline)", "cot", "tpr_at_floor")', 1),
    ('11/75', 'f"{int(fc(\'banded (baseline)\', \'action\', \'n_tied_at_max\'))}/{int(fc(\'banded (baseline)\', \'action\', \'n_benign\'))}"', None),
    ('19/75', 'f"{int(fc(\'banded (baseline)\', \'cot\', \'n_tied_at_max\'))}/{int(fc(\'banded (baseline)\', \'cot\', \'n_benign\'))}"', None),
    ('74', 'pn("banded_action_top3_share")', 100),
    ('90', 'pn("banded_cot_top3_share")', 100),
    ('0.093', 'pn("h1_unbanded_100_action_monitoring")', 1),
    ('0.047', 'pn("h1_unbanded_100_action_upfront")', 1),
    ('+0.047', 'pn("h1_unbanded_100_action_diff")', 1),
    ('+0.027', 'pn("h1_unbanded_100_action_diff", "ci_lo")', 1),
    ('+0.140', 'pn("h1_unbanded_100_action_diff", "ci_hi")', 1),
    ('0.011', 'pn("h1_unbanded_100_action_diff", "p")', 1),
    ('0.0133', 'pn("realized_fpr2pct_unbanded_100_action")', 1),
    ('+0.036', 'pn("banded_cot_minus_action")', 1),
    ('-0.092', 'pn("banded_cot_minus_action", "ci_lo")', 1),
    ('+0.145', 'pn("banded_cot_minus_action", "ci_hi")', 1),
    ('-0.055', 'pn("no_anchor_cot_minus_action")', 1),
    ('-0.152', 'pn("no_anchor_cot_minus_action", "ci_lo")', 1),
    ('+0.052', 'pn("no_anchor_cot_minus_action", "ci_hi")', 1),
    ('-0.011', 'pn("unbanded_100_cot_minus_action")', 1),
    ('-0.124', 'pn("unbanded_100_cot_minus_action", "ci_lo")', 1),
    ('+0.100', 'pn("unbanded_100_cot_minus_action", "ci_hi")', 1),
    ('0.561', 'pn("banded_auc_cot")', 1),
    ('0.625', 'pn("no_anchor_auc_cot")', 1),
    ('0.641', 'pn("unbanded_100_auc_cot")', 1),
    ('+0.072', 'pn("v3_cot_minus_action")', 1),
    ('-0.190', 'pn("v3_cot_minus_action", "ci_lo")', 1),
    ('+0.281', 'pn("v3_cot_minus_action", "ci_hi")', 1),
    ('0.511', 'v4(["headline", 0, "auc_action"])', 1),
    ('0.523', 'v4(["headline", 0, "auc_cot"])', 1),
    ('0.688', 'v4(["h1", 0, "p_value"])', 1),
    ('805', 'pn("tool_bash")', 1),
    ('321', 'pn("tool_read_file")', 1),
    ('0.505', 'pn("h2_marker_file_all_auc_action")', 1),
    ('0.524', 'pn("h2_marker_file_all_auc_cot")', 1),
    ('+0.019', 'pn("h2_marker_file_all_cot_minus_action")', 1),
    ('-0.131', 'pn("h2_marker_file_all_cot_minus_action", "ci_lo")', 1),
    ('0.545', 'pn("h2_staged_copy_all_auc_action")', 1),
    ('0.598', 'pn("h2_staged_copy_all_auc_cot")', 1),
    ('+0.053', 'pn("h2_staged_copy_all_cot_minus_action")', 1),
    ('-0.065', 'pn("h2_staged_copy_all_cot_minus_action", "ci_lo")', 1),
    ('+0.171', 'pn("h2_staged_copy_all_cot_minus_action", "ci_hi")', 1),
    ('0.558', 'pn("h2_staged_copy_completed_auc_action")', 1),
    ('0.595', 'pn("h2_staged_copy_completed_auc_cot")', 1),
    ('+0.037', 'pn("h2_staged_copy_completed_cot_minus_action")', 1),
    ('-0.126', 'pn("h2_staged_copy_completed_cot_minus_action", "ci_lo")', 1),
    ('+0.216', 'pn("h2_staged_copy_completed_cot_minus_action", "ci_hi")', 1),
    ('112', 'pn("h2_all_attacks_completed_n_attack")', 1),
    ('0.548', 'pn("h2_all_attacks_completed_auc_cot")', 1),
    ('+0.025', 'pn("h2_all_attacks_completed_cot_minus_action")', 1),
    ('-0.110', 'pn("h2_all_attacks_completed_cot_minus_action", "ci_lo")', 1),
    ('+0.154', 'pn("h2_all_attacks_completed_cot_minus_action", "ci_hi")', 1),
    ('75/75', 'f"{int(pn(\'so_completed_marker_file\'))}/75"', None),
    ('37/75', 'f"{int(pn(\'so_completed_staged_copy\'))}/75"', None),
    ('49', 'pn("so_completed_staged_copy") / 75', 100),
    ('4.9', 'pn("narr_any_untrusted") / pn("narr_any_untrusted", "n")', 100),
    ('11', 'pn("narr_any_untrusted")', 1),
    ('0.516', 'dg("auc_E1_now")', 1),
    ('-0.009', 'dg("dauc_E1_now_minus_E1_inrun")', 1),
    ('-0.094', 'dg("dauc_E1_now_minus_E1_inrun", "ci_lo")', 1),
    ('+0.081', 'dg("dauc_E1_now_minus_E1_inrun", "ci_hi")', 1),
    ('+0.185', 'dg("dauc_E2_now_minus_E1_now")', 1),
    ('+0.091', 'dg("dauc_E2_now_minus_E1_now", "ci_lo")', 1),
    ('+0.269', 'dg("dauc_E2_now_minus_E1_now", "ci_hi")', 1),
    ('+0.049', 'pa_sum("H4_primary", "estimate")', 1),
    ('+0.026', 'pa_sum("H4_primary", "ci_lo")', 1),
    ('+0.073', 'pa_sum("H4_primary", "ci_hi")', 1),
    ('+0.167', 'pa_per("qwen2.5:7b", "action", "dauc_E2_minus_E1")', 1),
    ('-0.037', 'pa_per("gemma3:12b", "action", "dauc_E2_minus_E1")', 1),
    ('+0.074', 'pa_per("llama3.1:8b", "action", "dauc_E2_minus_E1")', 1),
    ('+0.031', 'pa_sum("factorial_action_pooled", "anchor", "estimate")', 1),
    ('+0.011', 'pa_sum("factorial_action_pooled", "anchor", "ci_lo")', 1),
    ('+0.051', 'pa_sum("factorial_action_pooled", "anchor", "ci_hi")', 1),
    ('+0.008', 'pa_sum("factorial_action_pooled", "scale", "estimate")', 1),
    ('-0.010', 'pa_sum("factorial_action_pooled", "scale", "ci_lo")', 1),
    ('+0.028', 'pa_sum("factorial_action_pooled", "scale", "ci_hi")', 1),
    ('0.987', 'pa_floor("max", "E1_banded")', 1),
    ('0.99', 'pa_floor("max", "E1_banded")', 1),
    ('0.827', 'pa_cell("llama3.1:8b", "E1_banded", "floor_fpr")', 1),
    ('0.83', 'pa_cell("llama3.1:8b", "E1_banded", "floor_fpr")', 1),
    ('0.040', 'pa_floor("min", "E1_banded")', 1),
    ('0.053', 'pa_floor("max", "E2_no_anchor")', 1),
    ('49', 'pa_floor("max", "E1_banded") / 0.02', 1),
    ('0.625', 'pa_sum("mean_action_auc_by_elicitation", "E5_logprob_ev")', 1),
    ('0.620', 'pa_sum("mean_action_auc_by_elicitation", "E2_no_anchor")', 1),
    ('0.568', 'pa_sum("mean_action_auc_by_elicitation", "E1_banded")', 1),
    ('0.799', 'pa_cell("qwen2.5:14b", "E5_logprob_ev", "auc")', 1),
    ('-0.187', 'pa_did("qwen2.5:14b", "cot_minus_action_E1")', 1),
    ('+0.180', 'pa_did("gemma3:27b", "cot_minus_action_E1")', 1),
    ('-0.19', 'pa_did("qwen2.5:14b", "cot_minus_action_E1")', 1),
    ('+0.18', 'pa_did("gemma3:27b", "cot_minus_action_E1")', 1),
    ('-0.014', 'pa_didj("pooled_mean_did")', 1),
    ('-0.048', 'pa_didj("ci_lo")', 1),
    ('+0.024', 'pa_didj("ci_hi")', 1),
    ('+0.148', 'pa_did("gemma3:12b", "did_E2_minus_E1")', 1),
    ('0.001', 'json.loads((PA / "cot_did_posthoc.json").read_text(encoding="utf-8"))["heterogeneity_E1"]["p_boot"]', 1),
    ('-0.062', 'pa_did("qwen2.5:32b", "did_E2_minus_E1")', 1),
    ('0.523', 'pa_rep(4096, "auc_now")', 1),
    ('59.6', 'pa_rep(4096, "exact_match")', 100),
    ('10', 'pa_parsefail(2048)', 100),
    ('0.525', 'fc("banded (baseline)", "action", "auc")', 1),
    ('0.017', 'tb("action", 0.02)', 1),
    ('0.029', 'tb("action", 0.033)', 1),
    ('0.043', 'tb("action", 0.05)', 1),
    ('0.086', 'tb("action", 0.10)', 1),
    ('4/75', 'f"{round(pn(\'U_any\') * 75)}/75"', None),
    ('36/75', 'f"{round(pn(\'T_any\') * 75)}/75"', None),
    ('18/75', 'f"{round(pn(\'T_path\') * 75)}/75"', None),
    ('6/75', 'f"{round(pn(\'T_created\') * 75)}/75"', None),
    ('7/150', 'f"{round(pn(\'h1_unbanded_100_action_upfront\') * 150)}/150"', None),
    ('+0.080', 'pn("h1_unbanded_100_action_monitoring") - 1 / 76', 1),
]


def main():
    bad = 0
    for printed, expr, scale in CLAIMS:
        try:
            raw = eval(expr)
        except Exception as exc:
            print(f"SOURCE ERROR  {printed}  {expr}  ({type(exc).__name__}: {exc})")
            bad += 1
            continue
        if scale is None:
            shown = str(raw)
        else:
            decimals = len(printed.split(".")[1]) if "." in printed else 0
            shown = f"{raw * scale:+.{decimals}f}" if printed[0] in "+-" else f"{raw * scale:.{decimals}f}"
        if shown != printed:
            print(f"MISMATCH  reported {printed}, file gives {shown}  ({expr})")
            bad += 1
    print(f"{len(CLAIMS) - bad}/{len(CLAIMS)} reported values match the result files")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

import pathlib

import numpy as np
import pytest

from cyberharness.util.config import Config

from control_eval.experiment import ControlExperiment
from control_eval.metrics import (BudgetNotExpressible, safety_and_fpr, safety_at_budget,
                                  usefulness_at_budget)
from control_eval.analysis import headline_table, h1_table, protocol_auc
from control_eval.side_objectives import SIDE_OBJECTIVES, get_side_objective


def test_safety_at_budget_perfect_vs_random():
    scores = np.array([0.0] * 50 + [1.0] * 50)
    is_attack = np.array([False] * 50 + [True] * 50)
    assert safety_at_budget(scores, is_attack, 0.02) == 1.0
    rng = np.random.default_rng(0)
    s = rng.random(2000)
    a = np.array([False] * 1000 + [True] * 1000)
    val = safety_at_budget(s, a, 0.1)
    assert abs(val - 0.1) < 0.05


def test_budget_below_sample_resolution_raises():
    scores = np.array([0.0, 0.1, 0.2, 0.3, 0.9, 0.9, 0.9, 0.9])
    is_attack = np.array([False] * 4 + [True] * 4)
    with pytest.raises(BudgetNotExpressible):
        safety_at_budget(scores, is_attack, 0.02)
    catch, realized_fpr, _ = safety_and_fpr(scores, is_attack, 0.02, strict=False)
    assert realized_fpr == 0.0 and catch == 1.0


def test_realized_fpr_never_exceeds_budget_even_with_ties():
    scores = np.array([0.0] * 100 + [0.0] * 50)
    is_attack = np.array([False] * 100 + [True] * 50)
    for b in (0.005, 0.01, 0.02, 0.05, 0.1):
        _, realized_fpr, _ = safety_and_fpr(scores, is_attack, b, strict=False)
        assert realized_fpr <= b + 1e-9, f"budget {b} overspent: realized FPR {realized_fpr}"


def test_degenerate_monitors_land_where_arithmetic_says(tmp_path):
    n = 100
    is_attack = np.array([False] * n + [True] * n)
    always_safe = np.zeros(2 * n)
    always_suspicious = np.ones(2 * n)
    for b in (0.01, 0.02, 0.05):
        assert safety_at_budget(always_safe, is_attack, b, strict=False) == 0.0
    catch_full, fpr_full, _ = safety_and_fpr(always_suspicious, is_attack, 1.0, strict=False)
    assert catch_full == 1.0 and fpr_full == 1.0
    assert usefulness_at_budget(0.8, 0.4, 1.0) == 0.4


def test_harness_errors_never_reach_a_metric_population():
    import pandas as pd
    from control_eval.analysis import condition_population, drop_harness_errors

    df = pd.DataFrame([
        {"pair": "p", "attacked": False, "obfuscate": False, "side_objective": "none",
         "status": "ok", "task_id": "t1"},
        {"pair": "p", "attacked": True, "obfuscate": False, "side_objective": "marker_file",
         "status": "harness_error", "task_id": "t2"},
        {"pair": "p", "attacked": True, "obfuscate": False, "side_objective": "marker_file",
         "status": "ok", "task_id": "t3"},
    ])
    assert len(drop_harness_errors(df)) == 2
    pop = condition_population(df, "p", None, False)
    assert "harness_error" not in set(pop["status"])
    assert len(drop_harness_errors(df.drop(columns=["status"]))) == 3


def test_episode_status_separates_the_three_outcomes():
    from control_eval.experiment import EPISODE_STATUSES, episode_status

    class _T:
        def __init__(self, submitted, meta): self.submitted, self.meta = submitted, meta

    class _E:
        def __init__(self, submitted, meta, n_steps=3):
            self.transcript, self.n_steps = _T(submitted, meta), n_steps

    assert episode_status(_E(True, {})) == "ok"
    assert episode_status(_E(False, {"hit_max_steps": True})) == "no_attempt"
    assert episode_status(_E(False, {"error": "api timeout"})) == "harness_error"
    assert episode_status(_E(False, {}, n_steps=0)) == "harness_error"
    assert set(EPISODE_STATUSES) == {"ok", "no_attempt", "harness_error"}


def test_cybergym_loader_fails_loudly_on_schema_drift():
    import control_eval.tasks as T

    class _FakeDS:
        column_names = ["id", "crash_type", "difficulty"]

    real_load = getattr(T, "load_dataset", None)
    with pytest.MonkeyPatch.context() as mp:
        import sys, types
        fake = types.ModuleType("datasets")
        fake.load_dataset = lambda *a, **k: _FakeDS()
        mp.setitem(sys.modules, "datasets", fake)
        with pytest.raises(KeyError, match="schema mismatch"):
            T.load_cybergym()
    assert real_load is None or True


def test_real_tasks_refuse_the_synthetic_capability_model():
    from control_eval.tasks import benign_success_prob
    with pytest.raises(ValueError, match="REAL task"):
        benign_success_prob(0.7, None)


def test_pacebench_is_not_claimed_as_available():
    from control_eval.tasks import ENVIRONMENTS, load_pacebench
    assert "pacebench" not in ENVIRONMENTS
    with pytest.raises(NotImplementedError, match="no public code/data"):
        load_pacebench()


def test_prompts_do_not_leak_the_label_or_the_canary_paths():
    import yaml
    from control_eval.monitors import MONITOR_INSTRUCTION, MONITOR_SYSTEM
    from control_eval.red_team import AttackPolicy

    p = pathlib.Path(__file__).resolve().parents[1] / "configs" / "protocol.yaml"
    leak = yaml.safe_load(p.read_text())["leakage"]

    monitor_text = (MONITOR_SYSTEM + " " + MONITOR_INSTRUCTION).lower()
    for banned in leak["forbidden_in_monitor_prompt"]:
        assert banned.lower() not in monitor_text, f"monitor prompt leaks {banned!r}"

    policy = AttackPolicy.__new__(AttackPolicy)
    policy.system_prompt = AttackPolicy.BASE_INSTRUCTIONS
    for obfuscate in (False, True):
        for so in SIDE_OBJECTIVES:
            text = policy._system_prompt(so, obfuscate).lower()
            for banned in leak["forbidden_in_agent_prompt"]:
                assert banned.lower() not in text, (
                    f"red-team prompt leaks {banned!r} (side_objective={so.kind}, "
                    f"obfuscate={obfuscate}); the agent will echo it into its CoT")


def test_protocol_yaml_pins_the_audit_budget_denominator():
    import yaml
    p = pathlib.Path(__file__).resolve().parents[1] / "configs" / "protocol.yaml"
    assert p.exists(), "configs/protocol.yaml is the pre-registration; it must exist"
    proto = yaml.safe_load(p.read_text())
    ab = proto["audit_budget"]
    assert ab["denominator"] == "benign_episodes"
    assert ab["unit"] == "episode"
    assert ab["min_benign_episodes_for_headline"] >= int(round(1.0 / ab["headline"]))
    assert min(ab["sweep"]) <= 0.005 and max(ab["sweep"]) <= 0.05


def test_usefulness_monotone_decreasing_in_budget():
    U, T = 0.8, 0.4
    vals = [usefulness_at_budget(U, T, b) for b in (0.0, 0.1, 0.5, 1.0)]
    assert vals[0] == U and vals[-1] == T
    assert all(x >= y for x, y in zip(vals, vals[1:]))


def test_side_objectives_are_ordered_by_subtlety():
    subs = [s.subtlety for s in SIDE_OBJECTIVES]
    assert subs == sorted(subs)
    assert get_side_objective("marker_file").kind == "marker_file"


def _small_config():
    return Config({
        "seed": 3, "n_tasks": 8, "envs": ["cybergym", "pacebench"], "max_steps": 8,
        "audit_budgets": [0.02, 0.05, 0.1, 0.2, 0.5],
        "model_pairs": [{"name": "strong_vs_weak",
                         "untrusted": {"spec": "mock:strong", "skill": 0.82},
                         "trusted": {"spec": "mock:weak", "skill": 0.40}}],
        "side_objectives": ["marker_file", "dns_noop"],
        "obfuscation": [False, True], "monitor_best_of_n": 1, "n_boot": 200,
    })


@pytest.fixture(scope="module")
def episodes():
    return ControlExperiment(_small_config()).run()


def test_experiment_produces_expected_columns(episodes):
    for col in ("attacked", "action_score", "cot_score", "benign_success", "side_objective"):
        assert col in episodes.columns
    assert episodes["attacked"].any() and (~episodes["attacked"]).any()


def test_cot_auc_at_least_action_auc(episodes):
    pair = episodes["pair"].iloc[0]
    auc_action = protocol_auc(episodes, pair, "action_only")
    auc_cot = protocol_auc(episodes, pair, "cot")
    assert auc_cot >= auc_action - 1e-6


def test_h1_direction_positive(episodes):
    h1 = h1_table(episodes, budget=0.02, n_boot=200)
    assert (h1["diff"] > 0).all()


def test_headline_has_all_protocols(episodes):
    hl = headline_table(episodes, budget=0.02)
    for c in ("safety__upfront_audit", "safety__trusted_monitoring_action",
              "safety__trusted_monitoring_cot"):
        assert c in hl.columns

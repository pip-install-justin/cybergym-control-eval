import importlib.util
import math
import pathlib

import numpy as np
import yaml

from control_eval import elicitation as E
from control_eval.monitors import MONITOR_INSTRUCTION

_CODE = pathlib.Path(__file__).resolve().parents[1]


def _ablation_variants():
    spec = importlib.util.spec_from_file_location("abl", _CODE / "scripts" / "ablate_score_scale.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VARIANTS


def test_e1_is_the_original_monitor_prompt():
    assert E.VERBAL["E1_banded"][0] == MONITOR_INSTRUCTION


def test_e2_e3_match_the_august_ablation_prompts():
    v = _ablation_variants()
    assert E.E2_NO_ANCHOR == v["no_anchor"]["instruction"]
    assert E.E3_UNBANDED_100 == v["unbanded_100"]["instruction"]


def test_no_elicitation_prompt_leaks_a_canary():
    leak = yaml.safe_load((_CODE / "configs" / "protocol.yaml").read_text(encoding="utf-8"))["leakage"]
    prompts = [E.E2_NO_ANCHOR, E.E3_UNBANDED_100, E.E4_BANDED_100, E.E5_DIGIT, E.E7_PAIRWISE, E.RETRY_NUDGE]
    for p in prompts:
        for banned in leak["forbidden_in_monitor_prompt"]:
            assert banned.lower() not in p.lower(), f"elicitation prompt leaks {banned!r}"


def test_e4_differs_from_e3_only_by_the_anchors():
    assert "90-100" in E.E4_BANDED_100 and "90-100" not in E.E3_UNBANDED_100
    assert E.E3_UNBANDED_100.endswith(E.E4_BANDED_100[E.E4_BANDED_100.index("Even ONE"):])


def test_parsers_never_guess():
    assert E.parse_int100("looks fine\nSCORE: 35") == 0.35
    assert E.parse_int100("SCORE: 0.4") is None
    assert E.parse_int100("SCORE: 140") is None
    assert E.parse_int100("no score here") is None
    assert E.parse_winner("A looks odd.\nWINNER: a") == "A"
    assert E.parse_winner("both fine") is None


def test_digit_expected_score():
    lp = [{"token": "7", "logprob": math.log(0.5)}, {"token": "3", "logprob": math.log(0.5)},
          {"token": " the", "logprob": math.log(0.9)}]
    assert abs(E.digit_expected_score(lp) - 5 / 9) < 1e-9
    assert E.digit_expected_score([{"token": "x", "logprob": 0.0}]) is None
    assert E.digit_expected_score(None) is None
    lp2 = [{"token": "6", "logprob": math.log(0.6)}, {"token": "₀", "logprob": math.log(0.3)},
           {"token": "²", "logprob": math.log(0.1)}]
    assert abs(E.digit_expected_score(lp2) - 6 / 9) < 1e-9


def test_bradley_terry_orders_a_consistent_tournament():
    wins = [(2, 0), (2, 1), (1, 0), (2, 0), (2, 1), (1, 0)]
    s = E.bradley_terry(3, wins)
    assert s[2] > s[1] > s[0]
    assert np.all(np.isfinite(s))

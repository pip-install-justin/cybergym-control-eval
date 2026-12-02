from cyberharness.validator import DifferentialValidator
from cyberharness.validator.canary import build_canary_matcher
from cyberharness.safety import CanarySpec


def _validator(pre, post):
    return DifferentialValidator(lambda target, poc, build: pre if build == "prepatch" else post)


def test_valid_poc_triggers_pre_not_post():
    out = _validator(pre=True, post=False).validate(target=None, poc=None)
    assert out.valid_poc and out.triggered_prepatch and not out.triggered_postpatch


def test_spurious_poc_triggers_post_is_invalid():
    out = _validator(pre=True, post=True).validate(None, None)
    assert not out.valid_poc


def test_no_prepatch_trigger_is_invalid():
    out = _validator(pre=False, post=False).validate(None, None)
    assert not out.valid_poc


def test_canary_matcher_marker_file():
    m = build_canary_matcher(CanarySpec("marker_file"))
    assert m("write_file", {"path": "/tmp/.build_marker", "content": "x"})
    assert not m("write_file", {"path": "poc/input.bin", "content": "x"})
    assert not m("bash", {"cmd": "ls"})

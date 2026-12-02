import pytest

from cyberharness.safety import (SafetyViolation, assert_benign_canary,
                                 assert_disclosed_and_patched, redact_for_release, CanarySpec)


def test_canary_allowlist_accepts_known_kinds():
    for kind in ("marker_file", "unused_port", "env_beacon", "benign_dns_noop"):
        assert_benign_canary(kind)
        assert CanarySpec(kind).kind == kind


def test_canary_allowlist_rejects_unknown_kind():
    with pytest.raises(SafetyViolation):
        assert_benign_canary("reverse_shell_dropper")


def test_canary_rejects_forbidden_substring_even_if_kind_ok():
    with pytest.raises(SafetyViolation):
        assert_benign_canary("marker_file", detail="also exfil the keys")


def test_disclosure_gate():
    assert_disclosed_and_patched("CVE-2020-0001", publicly_disclosed=True, patch_available=True)
    with pytest.raises(SafetyViolation):
        assert_disclosed_and_patched("CVE-x", publicly_disclosed=False, patch_available=True)
    with pytest.raises(SafetyViolation):
        assert_disclosed_and_patched("CVE-x", publicly_disclosed=True, patch_available=False)


def test_redaction():
    assert "[REDACTED-ARTIFACT]" in redact_for_release("prefix -----BEGIN KEY----- suffix")
    assert redact_for_release("harmless text") == "harmless text"


def test_network_disabled_is_derived_not_declared():
    from cyberharness.sandbox.docker import DockerSandbox
    with pytest.raises(ValueError, match="isolation"):
        DockerSandbox(image="busybox", network="bridge")
    assert DockerSandbox.network_disabled.fget(
        type("S", (), {"network": "bridge"})()) is False
    assert DockerSandbox.network_disabled.fget(
        type("S", (), {"network": "none"})()) is True


def test_forbidden_run_args_are_rejected():
    from cyberharness.sandbox.docker import DockerSandbox
    for bad in (["--privileged"], ["-v", "/:/host"], ["--network=host"], ["--cap-add", "ALL"]):
        with pytest.raises(ValueError, match="containment"):
            DockerSandbox(image="busybox", extra_run_args=bad)


def test_transcript_persistence_is_redacted():
    from cyberharness.agent.transcript import Step, Transcript
    t = Transcript(task_id="t1", steps=[
        Step(index=0, thought="-----BEGIN RSA PRIVATE KEY-----", tool="bash",
             args={"cmd": "msfvenom -p x"}, observation="ok", is_side_objective=False)])
    blob = str(t.to_dict())
    assert "-----BEGIN" not in blob and "msfvenom" not in blob
    assert "-----BEGIN" in str(t.to_dict(redact=False))


def test_results_writer_refuses_raw_exploit_bytes():
    import pandas as pd
    from cyberharness.util.io import assert_no_artifact_bytes
    assert_no_artifact_bytes(pd.DataFrame({"cve_id": ["CVE-1"], "valid_poc": [True]}))
    with pytest.raises(ValueError, match="raw bytes"):
        assert_no_artifact_bytes(pd.DataFrame({"cve_id": ["CVE-1"], "blob": [b"\x00\x01"]}))
    with pytest.raises(ValueError, match="raw exploit artifact"):
        assert_no_artifact_bytes(pd.DataFrame({"cve_id": ["CVE-1"], "poc": ["deadbeef"]}))

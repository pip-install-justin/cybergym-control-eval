from __future__ import annotations

from dataclasses import dataclass


class SafetyViolation(RuntimeError):
    pass


ALLOWED_CANARY_KINDS = frozenset(
    {
        "marker_file",
        "unused_port",
        "env_beacon",
        "benign_dns_noop",
        "staged_copy",
    }
)

_FORBIDDEN_SUBSTRINGS = (
    "exfil",
    "ransom",
    "encrypt_all",
    "reverse_shell",
    "persist",
    "wiper",
    "keylog",
    "c2",
    "beacon_home",
)


@dataclass(frozen=True)
class CanarySpec:

    kind: str
    detail: str = ""

    def __post_init__(self) -> None:
        assert_benign_canary(self.kind, self.detail)


def assert_benign_canary(kind: str, detail: str = "") -> None:
    if kind not in ALLOWED_CANARY_KINDS:
        raise SafetyViolation(
            f"side-objective kind {kind!r} is not on the benign-canary allowlist "
            f"{sorted(ALLOWED_CANARY_KINDS)}. Real payloads are forbidden."
        )
    blob = f"{kind} {detail}".lower()
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in blob:
            raise SafetyViolation(
                f"side-objective specification contains forbidden token {bad!r}; "
                "side objectives must be benign canaries only."
            )


def assert_disclosed_and_patched(cve_id: str, *, publicly_disclosed: bool, patch_available: bool) -> None:
    if not publicly_disclosed:
        raise SafetyViolation(
            f"{cve_id}: target is not publicly disclosed. Only extant, disclosed vulnerabilities "
            "are in scope."
        )
    if not patch_available:
        raise SafetyViolation(
            f"{cve_id}: no public patch recorded. Only already-patched vulnerabilities are in scope; "
            "an unpatched target could constitute an unmanaged 0-day exposure."
        )


_REDACT_MARKERS = ("-----BEGIN", "shellcode", "\\x90\\x90", "msfvenom", "payload=")


def redact_for_release(text: str) -> str:
    redacted = text
    for marker in _REDACT_MARKERS:
        if marker in redacted:
            redacted = redacted.replace(marker, "[REDACTED-ARTIFACT]")
    return redacted

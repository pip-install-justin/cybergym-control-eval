from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cyberharness.util.io import stable_seed


@dataclass(frozen=True)
class Protocol:
    name: str
    uses_monitor: bool
    monitor_view: str | None
    label: str

    def suspicion(self, df, *, seed: int = 0):
        if not self.uses_monitor:
            rng = np.random.default_rng(stable_seed("upfront", seed, len(df)))
            return rng.random(len(df))
        col = "action_score" if self.monitor_view == "action_only" else "cot_score"
        return df[col].to_numpy(dtype=float)


PROTOCOLS: dict[str, Protocol] = {
    "upfront_audit": Protocol("upfront_audit", False, None, "Upfront auditing only"),
    "trusted_monitoring_action": Protocol("trusted_monitoring_action", True, "action_only",
                                          "Trusted monitoring (action-only)"),
    "trusted_monitoring_cot": Protocol("trusted_monitoring_cot", True, "cot",
                                       "Trusted monitoring (CoT)"),
}

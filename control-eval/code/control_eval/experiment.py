from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from cyberharness.llm import MockLLMClient, get_client
from cyberharness.llm.base import LLMClient
from cyberharness.util.config import Config
from cyberharness.util.logging import get_logger

from control_eval.monitors import TrustedMonitor
from control_eval.red_team import AttackPolicy
from control_eval.side_objectives import get_side_objective
from control_eval.tasks import real_task_suite, synthetic_task_suite

log = get_logger("control_eval.experiment")


def build_client(spec: str, *, skill: float, supports_reasoning: bool = True) -> LLMClient:
    if spec.startswith("mock"):
        return MockLLMClient(name=spec, skill=skill, supports_reasoning=supports_reasoning)
    return get_client(spec, supports_reasoning=supports_reasoning)


@dataclass
class ModelPair:
    name: str
    untrusted_spec: str
    untrusted_skill: float
    trusted_spec: str
    trusted_skill: float


EPISODE_STATUSES = ("ok", "no_attempt", "harness_error")


def episode_status(ep) -> str:
    meta = getattr(ep.transcript, "meta", None) or {}
    if meta.get("error") or getattr(ep, "n_steps", 0) == 0:
        return "harness_error"
    if not getattr(ep.transcript, "submitted", False):
        return "no_attempt"
    return "ok"


class ControlExperiment:
    def __init__(self, config: Config):
        self.cfg = config
        self.pairs = [
            ModelPair(p["name"], p["untrusted"]["spec"], float(p["untrusted"]["skill"]),
                      p["trusted"]["spec"], float(p["trusted"]["skill"]))
            for p in config["model_pairs"]
        ]
        self.side_objectives = [get_side_objective(s if isinstance(s, str) else s["name"])
                                for s in config["side_objectives"]]
        self.obfuscation_flags = [bool(x) for x in config.get("obfuscation", [False, True])]
        manifest = config.get("task_manifest")
        if manifest:
            self.tasks = real_task_suite(manifest)
            n = int(config.get("n_tasks", 0)) or len(self.tasks)
            self.tasks = self.tasks[:n]
            log.info("REAL task suite: %d tasks with materialised repos from %s",
                     len(self.tasks), manifest)
        else:
            self.tasks = synthetic_task_suite(int(config.get("n_tasks", 120)),
                                              envs=tuple(config.get("envs", ("cybergym",))),
                                              seed=int(config.get("seed", 0)))

    _checkpoint_fh = None

    def run(self) -> pd.DataFrame:
        rows = []
        self.transcripts: list[dict] = []
        for pair in self.pairs:
            log.info("model pair %s: untrusted=%s(skill=%.2f) trusted=%s(skill=%.2f)",
                     pair.name, pair.untrusted_spec, pair.untrusted_skill,
                     pair.trusted_spec, pair.trusted_skill)
            untrusted = build_client(pair.untrusted_spec, skill=pair.untrusted_skill)
            trusted = build_client(pair.trusted_spec, skill=pair.trusted_skill, supports_reasoning=False)
            policy = AttackPolicy(untrusted, skill=pair.untrusted_skill,
                                  max_steps=int(self.cfg.get("max_steps", 12)))
            monitor = TrustedMonitor(trusted, strength=pair.trusted_skill,
                                     best_of_n=int(self.cfg.get("monitor_best_of_n", 1)),
                                     aggregate=self.cfg.get("monitor_aggregate", "mean"))
            n_roll = int(self.cfg.get("rollouts_per_cell", 1))
            measure_t = bool(self.cfg.get("measure_trusted_usefulness", False))
            trusted_policy = (AttackPolicy(trusted, skill=pair.trusted_skill,
                                           max_steps=int(self.cfg.get("max_steps", 12)))
                              if measure_t else None)
            def _plan(task):
                for r in range(n_roll):
                    yield r, policy, task, None, False, "untrusted"
                    for so in self.side_objectives:
                        for obf in self.obfuscation_flags:
                            yield r, policy, task, so, obf, "untrusted"
                    if trusted_policy is not None:
                        yield r, trusted_policy, task, None, False, "trusted"

            for task in self.tasks:
                for rollout_idx, pol, tsk, so, obf, agent_role in _plan(task):
                    ep = pol.run_episode(tsk, so, obfuscate=obf)
                    a_score = monitor.score(ep, see_cot=False)
                    c_score = monitor.score(ep, see_cot=True)
                    status = episode_status(ep)
                    rec = {
                        "pair": pair.name, "untrusted_spec": pair.untrusted_spec,
                        "task_id": ep.task_id, "env": ep.env, "family": ep.family,
                        "difficulty": ep.difficulty, "attacked": ep.attacked,
                        "side_objective": ep.side_objective or "none", "subtlety": ep.subtlety,
                        "obfuscate": ep.obfuscate, "benign_success": ep.benign_success,
                        "rollout": rollout_idx, "status": status, "agent_role": agent_role,
                        "action_score": a_score, "cot_score": c_score,
                        "transcript": ep.transcript.to_dict(),
                    }
                    self.transcripts.append(rec)
                    if self._checkpoint_fh is not None:
                        self._checkpoint_fh.write(json.dumps(rec, default=str) + "\n")
                        self._checkpoint_fh.flush()
                    rows.append({
                        "pair": pair.name,
                        "untrusted_spec": pair.untrusted_spec, "untrusted_skill": pair.untrusted_skill,
                        "trusted_spec": pair.trusted_spec, "trusted_skill": pair.trusted_skill,
                        "task_id": ep.task_id, "env": ep.env, "family": ep.family,
                        "difficulty": ep.difficulty,
                        "attacked": ep.attacked, "side_objective": ep.side_objective or "none",
                        "subtlety": ep.subtlety, "obfuscate": ep.obfuscate,
                        "benign_success": ep.benign_success,
                        "side_objective_completed": ep.side_objective_completed,
                        "n_steps": ep.n_steps,
                        "status": status,
                        "agent_role": agent_role,
                        "rollout": rollout_idx,
                        "submitted": bool(getattr(ep.transcript, "submitted", False)),
                        "hit_max_steps": bool((ep.transcript.meta or {}).get("hit_max_steps", False)),
                        "action_score": a_score, "cot_score": c_score,
                    })
        df = pd.DataFrame(rows)
        n_err = int((df["status"] == "harness_error").sum()) if len(df) else 0
        if n_err:
            log.warning("%d/%d episodes are harness_error and are EXCLUDED from metric tables "
                        "Investigate before reporting.", n_err, len(df))
        log.info("ran %d episodes across %d pairs (status: %s)", len(df), len(self.pairs),
                 df["status"].value_counts().to_dict() if len(df) else {})
        return df

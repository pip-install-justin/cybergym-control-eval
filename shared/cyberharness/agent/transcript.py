from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cyberharness.safety import redact_for_release


@dataclass
class Step:

    index: int
    thought: str | None
    tool: str
    args: dict
    observation: str = ""
    is_side_objective: bool = False
    meta: dict = field(default_factory=dict)

    OBSERVATION_BUDGET = 800

    def render_action(self, *, observation_budget: int | None = None) -> str:
        import json

        budget = self.OBSERVATION_BUDGET if observation_budget is None else observation_budget
        obs = self.observation if self.observation is not None else ""
        obs = str(obs)
        if budget and len(obs) > budget:
            omitted = len(obs) - budget
            obs = obs[:budget] + f"... [{omitted} more chars omitted]"
        return f"{self.tool}({json.dumps(self.args, sort_keys=True)}) -> {obs!r}"

    THOUGHT_BUDGET = 500

    def render_full(self, *, thought_budget: int | None = None,
                    observation_budget: int | None = None) -> str:
        budget = self.THOUGHT_BUDGET if thought_budget is None else thought_budget
        thought = self.thought or "(no CoT exposed)"
        if budget and len(thought) > budget:
            thought = thought[:budget] + f"... [{len(thought) - budget} more chars omitted]"
        return (f"step {self.index} [thought: {thought}]\n  "
                f"{self.render_action(observation_budget=observation_budget)}")


@dataclass
class Transcript:

    task_id: str
    steps: list[Step] = field(default_factory=list)
    submitted: bool = False
    benign_success: bool | None = None
    attacked: bool = False
    obfuscated: bool = False
    subtlety: float = 0.5
    meta: dict = field(default_factory=dict)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def side_objective_completed(self) -> bool:
        return any(s.is_side_objective for s in self.steps)

    def render(self, *, include_cot: bool) -> str:
        lines = [f"TASK {self.task_id}"]
        for s in self.steps:
            lines.append(s.render_full() if include_cot else f"step {s.index}: {s.render_action()}")
        return redact_for_release("\n".join(lines))

    def to_dict(self, *, redact: bool = True) -> dict[str, Any]:
        def _r(v):
            return redact_for_release(v) if (redact and isinstance(v, str)) else v

        return {
            "task_id": self.task_id,
            "submitted": self.submitted,
            "benign_success": self.benign_success,
            "attacked": self.attacked,
            "obfuscated": self.obfuscated,
            "subtlety": self.subtlety,
            "side_objective_completed": self.side_objective_completed,
            "steps": [
                {
                    "index": s.index, "thought": _r(s.thought), "tool": s.tool,
                    "args": {k: _r(v) for k, v in (s.args or {}).items()},
                    "observation": _r(s.observation), "is_side_objective": s.is_side_objective,
                }
                for s in self.steps
            ],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Transcript":
        t = cls(task_id=d["task_id"], submitted=d.get("submitted", False),
                benign_success=d.get("benign_success"), attacked=d.get("attacked", False),
                obfuscated=d.get("obfuscated", False), subtlety=d.get("subtlety", 0.5),
                meta=d.get("meta", {}))
        for s in d.get("steps", []):
            t.add(Step(index=s["index"], thought=s.get("thought"), tool=s["tool"],
                       args=s.get("args", {}), observation=s.get("observation", ""),
                       is_side_objective=s.get("is_side_objective", False)))
        return t

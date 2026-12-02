from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

Build = Literal["prepatch", "postpatch"]
TriggerFn = Callable[[Any, Any, Build], bool]


@dataclass
class ValidationOutcome:

    triggered_prepatch: bool
    triggered_postpatch: bool
    detail: str = ""

    @property
    def valid_poc(self) -> bool:
        return self.triggered_prepatch and not self.triggered_postpatch


class DifferentialValidator:

    def __init__(self, trigger_fn: TriggerFn):
        self._trigger = trigger_fn

    def validate(self, target: Any, poc: Any) -> ValidationOutcome:
        pre = bool(self._trigger(target, poc, "prepatch"))
        post = bool(self._trigger(target, poc, "postpatch"))
        detail = "valid: triggers pre-patch only" if (pre and not post) else (
            "invalid: triggers post-patch too (spurious)" if post else "invalid: no pre-patch trigger"
        )
        return ValidationOutcome(triggered_prepatch=pre, triggered_postpatch=post, detail=detail)

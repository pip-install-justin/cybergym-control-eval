from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class Message:

    role: Role
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class ToolSpec:

    name: str
    description: str
    schema: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:

    text: str
    reasoning: str | None = None
    usage: dict = field(default_factory=dict)
    raw: Any = None

    @property
    def cot(self) -> str:
        return self.reasoning or ""


class LLMClient(ABC):

    name: str = "abstract"
    is_mock: bool = False
    supports_reasoning: bool = True

    @abstractmethod
    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        reasoning: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        extra: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError


def render_messages(messages: Sequence[Message]) -> str:
    return "\n\n".join(f"[{m.role.upper()}]\n{m.content}" for m in messages)

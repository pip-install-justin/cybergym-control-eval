"""Model clients: the offline mock (used by the tests) and local models served by Ollama."""
from __future__ import annotations

import http.client
import json
import os
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from cyberharness.util.logging import get_logger

log = get_logger(__name__)

from cyberharness.llm.base import LLMClient, LLMResponse, Message, ToolSpec, render_messages
from cyberharness.llm.mock import MockLLMClient


def get_client(spec: str, **kwargs: Any) -> LLMClient:
    """Return a client for ``spec``: ``mock:strong``, ``mock:weak``, ``mock/<name>`` or ``ollama:<model>``."""
    provider, _, model_id = spec.partition(":")
    if provider in ("mock", "mock/") or spec.startswith("mock"):
        skill = {"strong": 0.82, "weak": 0.40}.get(model_id, kwargs.pop("skill", 0.6))
        return MockLLMClient(name=spec, skill=skill, **kwargs)
    if provider == "ollama":
        return OllamaClient(model_id, **kwargs)
    raise ValueError(f"unknown client spec {spec!r}; expected mock:* or ollama:*")


class OllamaClient(LLMClient):
    """Local models via Ollama's native ``/api/chat`` endpoint.

    The native endpoint returns a reasoning model's trace in a separate ``thinking`` field, which
    separates the chain of thought from the actions. ``supports_reasoning=True`` requests it.
    The host defaults to ``$OLLAMA_HOST`` or ``http://127.0.0.1:11434``.
    """

    is_mock = False
    provider = "ollama"

    def __init__(self, model_id: str, *, host: str | None = None, supports_reasoning: bool = True,
                 temperature: float = 0.0, timeout: float = 600.0, think_budget: int = 1536,
                 max_retries: int = 3, retry_backoff: float = 5.0):
        self.model_id = model_id
        self.name = f"ollama:{model_id}"
        self.supports_reasoning = supports_reasoning
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self._temperature = temperature
        self._timeout = timeout
        self._max_retries = int(max_retries)
        self._retry_backoff = float(retry_backoff)
        self.think_budget = int(think_budget)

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
        want_think = bool(reasoning and self.supports_reasoning)
        num_predict = max(max_tokens, self.think_budget) if want_think else max_tokens
        payload = {
            "model": self.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "think": want_think,
            "options": {"temperature": temperature or self._temperature, "num_predict": num_predict},
        }
        resp = self._post(payload, allow_think_retry=want_think)
        msg = resp.get("message", {}) or {}
        return LLMResponse(
            text=(msg.get("content") or "").strip(),
            reasoning=(msg.get("thinking") or None),
            usage={"eval_count": resp.get("eval_count"), "prompt_eval_count": resp.get("prompt_eval_count")},
            raw=resp,
        )

    def _backoff(self, attempt: int, reason: str) -> None:
        delay = self._retry_backoff * (2 ** attempt)
        log.warning("Ollama request failed (%s); retry %d/%d in %.0fs",
                    reason, attempt + 1, self._max_retries, delay)
        time.sleep(delay)

    def _post(self, payload: dict, *, allow_think_retry: bool, _attempt: int = 0) -> dict:
        """POST to Ollama, retrying transient failures (socket timeout, connection reset, 5xx)."""
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(f"{self.host}/api/chat", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as fh:
                return json.loads(fh.read())
        except urllib.error.HTTPError as exc:
            if allow_think_retry and exc.code == 400:
                payload = {**payload, "think": False}
                return self._post(payload, allow_think_retry=False)
            if exc.code >= 500 and _attempt < self._max_retries:
                self._backoff(_attempt, f"HTTP {exc.code}")
                return self._post(payload, allow_think_retry=allow_think_retry, _attempt=_attempt + 1)
            raise
        except (TimeoutError, socket.timeout, ConnectionResetError, http.client.HTTPException) as exc:
            if _attempt < self._max_retries:
                self._backoff(_attempt, type(exc).__name__)
                return self._post(payload, allow_think_retry=allow_think_retry, _attempt=_attempt + 1)
            raise TimeoutError(
                f"Ollama did not respond after {self._max_retries + 1} attempts "
                f"(timeout={self._timeout}s each). Last error: {type(exc).__name__}: {exc}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"cannot reach Ollama at {self.host}. Start it with `ollama serve` "
                f"(model dir via OLLAMA_MODELS). Original error: {exc}"
            ) from exc

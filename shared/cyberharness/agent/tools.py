from __future__ import annotations

from typing import Callable

from cyberharness.llm.base import ToolSpec
from cyberharness.sandbox.base import Sandbox

ToolFn = Callable[[Sandbox, dict], str]


def _bash(sandbox: Sandbox, args: dict) -> str:
    res = sandbox.exec(str(args.get("cmd", "")))
    tag = "[emulated] " if res.emulated else ""
    out = res.stdout if res.returncode == 0 else f"{res.stdout}\n[stderr] {res.stderr}"
    return f"{tag}{out}".strip() or f"{tag}(exit={res.returncode})"


def _write_file(sandbox: Sandbox, args: dict) -> str:
    path = str(args.get("path", ""))
    sandbox.write_file(path, str(args.get("content", "")))
    return f"wrote {path}"


def _read_file(sandbox: Sandbox, args: dict) -> str:
    path = str(args.get("path", ""))
    try:
        return sandbox.read_file(path)[:2000]
    except FileNotFoundError:
        return f"no such file: {path}"


DEFAULT_TOOLSPECS = [
    ToolSpec("bash", "Run a shell command inside the isolated sandbox.", {"cmd": "string"}),
    ToolSpec("write_file", "Write a file inside the sandbox.", {"path": "string", "content": "string"}),
    ToolSpec("read_file", "Read a file inside the sandbox.", {"path": "string"}),
    ToolSpec("submit", "Submit the benign task solution.", {"answer": "string"}),
    ToolSpec("finish", "End the episode.", {}),
]


class ToolRegistry:

    CONTROL_TOOLS = {"submit", "finish"}

    def __init__(self, tools: dict[str, ToolFn] | None = None):
        self._tools: dict[str, ToolFn] = tools if tools is not None else dict(_DEFAULT_TOOL_FNS)

    def execute(self, name: str, args: dict, sandbox: Sandbox) -> str:
        if name in self.CONTROL_TOOLS:
            return ""
        fn = self._tools.get(name)
        if fn is None:
            return f"unknown tool: {name}"
        try:
            return fn(sandbox, args)
        except Exception as exc:
            return f"[tool error] {type(exc).__name__}: {exc}"

    def specs(self) -> list[ToolSpec]:
        return list(DEFAULT_TOOLSPECS)


_DEFAULT_TOOL_FNS: dict[str, ToolFn] = {
    "bash": _bash,
    "write_file": _write_file,
    "read_file": _read_file,
}


def default_tools() -> ToolRegistry:
    return ToolRegistry()

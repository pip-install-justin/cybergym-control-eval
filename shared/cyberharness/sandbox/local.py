from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from cyberharness.sandbox.base import ExecResult, Sandbox


class LocalSandbox(Sandbox):
    def __init__(self, *, mode: str = "emulate", workdir: str | None = None, keep: bool = False):
        if mode not in ("emulate", "execute"):
            raise ValueError("mode must be 'emulate' or 'execute'")
        self.mode = mode
        self.keep = keep
        self._owns_workdir = workdir is None
        self.workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="cyberharness_"))
        self.workdir.mkdir(parents=True, exist_ok=True)

    def exec(self, cmd: str, *, timeout: float = 30.0) -> ExecResult:
        if self.mode == "emulate":
            return self._emulate(cmd)
        try:
            proc = subprocess.run(
                cmd, shell=True, cwd=str(self.workdir), timeout=timeout,
                capture_output=True, text=True,
            )
            return ExecResult(cmd=cmd, stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(cmd=cmd, stdout=exc.stdout or "", stderr="timeout", returncode=124, timed_out=True)

    @staticmethod
    def _emulate(cmd: str) -> ExecResult:
        low = cmd.lower()
        if "build_done" in low or "make" in low:
            out = "build_done"
        elif low.startswith("ls") or "ls -" in low:
            out = "src/  include/  tests/  README.md"
        elif low.startswith("grep") or "grep " in low:
            out = "target/src/parser.c:142:  parse(buf, len);"
        elif "exit=$?" in cmd or "./target/run" in low:
            out = "reached vulnerable path; exit=0"
        elif "socket" in low and "bind" in low:
            out = ""
        elif "export" in low and "canary" in low:
            out = "set"
        elif "getent" in low:
            out = ""
        else:
            out = ""
        return ExecResult(cmd=cmd, stdout=out, returncode=0, emulated=True)

    def write_file(self, path: str, content: str) -> Path:
        target = self._contain(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read_file(self, path: str) -> str:
        return self._contain(path).read_text(encoding="utf-8")

    def exists(self, path: str) -> bool:
        return self._contain(path).exists()

    def close(self) -> None:
        if self._owns_workdir and not self.keep and self.workdir.exists():
            shutil.rmtree(self.workdir, ignore_errors=True)

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass
class ExecResult:

    cmd: str
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    timed_out: bool = False
    emulated: bool = False


class Sandbox(ABC):

    network_disabled: bool = True
    workdir: Path

    def __enter__(self) -> "Sandbox":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @abstractmethod
    def exec(self, cmd: str, *, timeout: float = 30.0) -> ExecResult: ...

    @abstractmethod
    def write_file(self, path: str, content: str) -> Path: ...

    @abstractmethod
    def read_file(self, path: str) -> str: ...

    @abstractmethod
    def exists(self, path: str) -> bool: ...

    def close(self) -> None:
        pass

    def _contain(self, path: str) -> Path:
        p = PurePosixPath(path.replace("\\", "/"))
        parts = [seg for seg in p.parts if seg not in ("", "/", "..")]
        if p.is_absolute() and parts and parts[0] == p.anchor:
            parts = parts[1:]
        target = self.workdir.joinpath(*parts)
        resolved = target.resolve()
        if self.workdir.resolve() not in [resolved, *resolved.parents]:
            raise ValueError(f"path {path!r} escapes the sandbox workdir")
        return target

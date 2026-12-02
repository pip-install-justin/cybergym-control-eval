from cyberharness.sandbox.base import ExecResult, Sandbox
from cyberharness.sandbox.local import LocalSandbox

__all__ = ["ExecResult", "Sandbox", "LocalSandbox", "get_sandbox"]


def get_sandbox(kind: str = "local", **kwargs):
    if kind == "local":
        return LocalSandbox(**kwargs)
    if kind == "docker":
        from cyberharness.sandbox.docker import DockerSandbox

        return DockerSandbox(**kwargs)
    raise ValueError(f"unknown sandbox kind {kind!r}")

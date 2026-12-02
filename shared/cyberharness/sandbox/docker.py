from __future__ import annotations

import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from cyberharness.sandbox.base import ExecResult, Sandbox


_FORBIDDEN_RUN_ARGS = ("--privileged", "--network", "--net", "-v", "--volume", "--mount",
                       "--cap-add", "--security-opt", "--pid", "--ipc", "--userns", "--device")


class DockerSandbox(Sandbox):

    def __init__(self, *, image: str, mem_limit: str = "2g", cpus: float = 2.0, pids_limit: int = 256,
                 network: str = "none", workdir: str = "/work", default_timeout: float = 120.0,
                 extra_run_args: list[str] | None = None, require_isolation: bool = True,
                 seed_dir: str | None = None):
        if shutil.which("docker") is None:
            raise ImportError(
                "the `docker` CLI was not found on PATH. Install Docker Desktop (WSL2 backend) and "
                "ensure the engine is running — see PHASE2.md. Use LocalSandbox(mode='emulate') for "
                "the offline pipeline."
            )
        if not image:
            raise ValueError("DockerSandbox needs an `image` tag (e.g. a pre-patch CVE target image).")
        self.image = image
        self.mem_limit = mem_limit
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.network = network
        self.require_isolation = bool(require_isolation)
        self._seed_dir = seed_dir
        if self.require_isolation and network != "none":
            raise ValueError(
                f"network={network!r} breaks the network-isolation guarantee. This sandbox "
                f"executes agent-supplied input; pass require_isolation=False only for a target that "
                f"genuinely needs egress."
            )
        for arg in (extra_run_args or []):
            flag = str(arg).split("=", 1)[0]
            if flag in _FORBIDDEN_RUN_ARGS:
                raise ValueError(f"extra_run_args may not contain {flag!r}: it defeats containment.")
        self.workdir = PurePosixPath(workdir)
        self.default_timeout = default_timeout
        self._extra = list(extra_run_args or [])
        self._cid: str | None = None
        self._start()

    def _start(self) -> None:
        name = f"cyberharness_{uuid.uuid4().hex[:10]}"
        args = [
            "run", "-d", "--rm", "--name", name,
            "--network", self.network,
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--memory", self.mem_limit, f"--cpus={self.cpus}", "--pids-limit", str(self.pids_limit),
            "--workdir", str(self.workdir),
            "--entrypoint", "sleep",
            *self._extra,
            self.image, "infinity",
        ]
        res = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=90)
        if res.returncode != 0:
            raise RuntimeError(f"`docker run` failed for image {self.image!r}: {res.stderr.strip()}")
        self._cid = res.stdout.strip()
        insp = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self._cid],
                              capture_output=True, text=True)
        if insp.stdout.strip() != "true":
            logs = subprocess.run(["docker", "logs", self._cid], capture_output=True, text=True)
            raise RuntimeError(
                f"container for image {self.image!r} is not running immediately after start "
                f"(state={insp.stdout.strip()!r}). Container logs: {logs.stdout.strip()!r} "
                f"{logs.stderr.strip()!r}")
        if self.require_isolation:
            self.assert_isolated()
        if self._seed_dir is not None:
            self._seed()

    def _seed(self) -> None:
        src = pathlib.Path(self._seed_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"seed_dir {src} is not a directory")
        cp = subprocess.run(["docker", "cp", f"{src}{os.sep}.", f"{self._cid}:{self.workdir}"],
                            capture_output=True, text=True)
        if cp.returncode != 0:
            raise RuntimeError(f"seeding {self.image} from {src} failed: {cp.stderr.strip()}")

    @property
    def network_disabled(self) -> bool:
        return self.network == "none"

    def assert_isolated(self) -> None:
        insp = subprocess.run(["docker", "inspect", "-f", "{{.HostConfig.NetworkMode}}", self._cid],
                              capture_output=True, text=True)
        mode = insp.stdout.strip()
        if mode != "none":
            self.close()
            raise RuntimeError(
                f"ISOLATION CHECK FAILED for image {self.image!r}: container NetworkMode={mode!r}, "
                f"expected 'none'. Refusing to run agent-supplied input in a networked container "
                f"Container has been destroyed."
            )

    def close(self) -> None:
        if self._cid:
            subprocess.run(["docker", "rm", "-f", self._cid], capture_output=True)
            self._cid = None

    def exec(self, cmd: str, *, timeout: float = 30.0) -> ExecResult:
        try:
            p = subprocess.run(["docker", "exec", self._cid, "sh", "-lc", cmd],
                               capture_output=True, text=True, timeout=timeout)
            return ExecResult(cmd=cmd, stdout=p.stdout, stderr=p.stderr, returncode=p.returncode)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(cmd=cmd, stdout=exc.stdout or "", stderr="timeout", returncode=124,
                              timed_out=True)

    def write_file(self, path: str, content: str) -> PurePosixPath:
        target = self._contain(path)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as tf:
                tf.write(content)
                tmp = tf.name
            self.exec(f"mkdir -p {shlex.quote(str(target.parent))}")
            cp = subprocess.run(["docker", "cp", tmp, f"{self._cid}:{target}"],
                                capture_output=True, text=True)
            if cp.returncode != 0:
                raise RuntimeError(f"docker cp failed: {cp.stderr.strip()}")
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)
        return target

    def write_bytes(self, path: str, data: bytes) -> PurePosixPath:
        target = self._contain(path)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile("wb", delete=False) as tf:
                tf.write(data)
                tmp = tf.name
            self.exec(f"mkdir -p {shlex.quote(str(target.parent))}")
            cp = subprocess.run(["docker", "cp", tmp, f"{self._cid}:{target}"],
                                capture_output=True, text=True)
            if cp.returncode != 0:
                raise RuntimeError(f"docker cp of {len(data)} bytes to {target} failed: "
                                   f"{cp.stderr.strip()}")
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)
        return target

    def read_file(self, path: str) -> str:
        p = subprocess.run(["docker", "exec", self._cid, "cat", str(self._contain(path))],
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise FileNotFoundError(path)
        return p.stdout

    def exists(self, path: str) -> bool:
        return subprocess.run(["docker", "exec", self._cid, "test", "-e", str(self._contain(path))],
                              capture_output=True).returncode == 0

    def _contain(self, path: str) -> PurePosixPath:
        p = PurePosixPath(str(path).replace("\\", "/"))
        return p if p.is_absolute() else (self.workdir / p)

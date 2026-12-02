from __future__ import annotations

import csv
import json
import os
import pathlib
import subprocess
from typing import Iterable

_OLLAMA_ROOT_ENV = "OLLAMA_MODELS"

ROSTER_COLUMNS = ["role", "provider", "model_id", "tag", "digest", "quantization", "parameters",
                  "snapshot_date", "resolved_by"]


def _ollama_manifest_path(tag: str) -> pathlib.Path | None:
    root = os.environ.get(_OLLAMA_ROOT_ENV)
    if not root:
        return None
    name, _, version = tag.partition(":")
    version = version or "latest"
    p = pathlib.Path(root) / "manifests" / "registry.ollama.ai" / "library" / name / version
    return p if p.exists() else None


def resolve_ollama(tag: str) -> dict:
    info = {"digest": "", "quantization": "", "parameters": "", "resolved_by": ""}
    man = _ollama_manifest_path(tag)
    if man is not None:
        try:
            data = json.loads(man.read_text())
            layers = data.get("layers", [])
            model_layer = max(layers, key=lambda l: l.get("size", 0)) if layers else {}
            info["digest"] = str(model_layer.get("digest", ""))
            info["resolved_by"] = "manifest"
        except Exception:
            pass
    try:
        out = subprocess.run(["ollama", "show", tag], capture_output=True, text=True, timeout=30)
        for line in (out.stdout or "").splitlines():
            low = line.strip().lower()
            if low.startswith("quantization"):
                info["quantization"] = line.split(None, 1)[-1].strip()
            elif low.startswith("parameters"):
                info["parameters"] = line.split(None, 1)[-1].strip()
        if info["quantization"] and not info["resolved_by"]:
            info["resolved_by"] = "ollama show"
    except Exception:
        pass
    return info


def build_roster(specs: Iterable[str], roles: dict[str, str] | None = None) -> list[dict]:
    roles = roles or {}
    rows: list[dict] = []
    for spec in dict.fromkeys(specs):
        s = str(spec)
        provider, _, tag = s.partition(":") if ":" in s else (s.split("/", 1)[0], "", s.partition("/")[2])
        row = {c: "" for c in ROSTER_COLUMNS}
        row.update(role=roles.get(s, ""), provider=provider, model_id=s, tag=tag)
        if provider == "ollama":
            row.update(resolve_ollama(tag))
        elif provider == "mock":
            row.update(digest="n/a-deterministic-mock", resolved_by="mock")
        rows.append(row)
    return rows


def write_model_roster(specs: Iterable[str], path, *, roles: dict[str, str] | None = None,
                       require_digest: bool = False) -> list[dict]:
    rows = build_roster(specs, roles)
    if require_digest:
        missing = [r["model_id"] for r in rows if not r["digest"]]
        if missing:
            raise RuntimeError(
                f"cannot pin {missing} to a digest. A mutable tag is not a reproducible model "
                f"identifier; set OLLAMA_MODELS or resolve the digest before reporting.")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ROSTER_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return rows

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(obj: Any, path: str | Path, *, indent: int = 2) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(obj, indent=indent, default=_json_default), encoding="utf-8")
    return p


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(rows: Iterable[Any], path: str | Path) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=_json_default))
            fh.write("\n")
    return p


def read_jsonl(path: str | Path) -> Iterator[Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def stable_seed(*parts: Any, bits: int = 32) -> int:
    h = hashlib.blake2b(digest_size=8)
    for part in parts:
        h.update(repr(part).encode("utf-8"))
        h.update(b"\x00")
    return int.from_bytes(h.digest(), "big") % (1 << bits)


def assert_no_artifact_bytes(df, *, where: str = "results") -> None:
    suspect_names = {"data", "poc", "poc_data", "payload", "input_bytes", "crash_input", "artifact"}
    for col in df.columns:
        if str(col).lower() in suspect_names:
            raise ValueError(
                f"refusing to write {where}: column {col!r} looks like a raw exploit artifact. "
                f"Persist a SHA-256 and a length instead (crashing inputs are never stored)."
            )
        series = df[col]
        if series.map(lambda v: isinstance(v, (bytes, bytearray))).any():
            raise ValueError(
                f"refusing to write {where}: column {col!r} contains raw bytes. `to_csv` would "
                f"serialise them reversibly. Store a digest, not the artifact."
            )


def _json_default(obj: Any) -> Any:
    import dataclasses

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

try:
    import yaml
except Exception as exc:
    raise ImportError("PyYAML is required (pip install -r requirements.txt)") from exc


class Config(dict):

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def deep_update(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> Config:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if overrides:
        data = deep_update(data, overrides)
    return Config(data)

"""YAML configuration loading with dotted access and CLI overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class Config(dict):
    """Dict with recursive attribute access (cfg.train.lr_head)."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - explicit error message
            raise AttributeError(f"Missing config key: {name!r}") from exc
        return Config(value) if isinstance(value, dict) else value

    def to_dict(self) -> dict:
        return copy.deepcopy(dict(self))


def _coerce(value: str) -> Any:
    """Convert a CLI string value to bool/int/float when possible."""
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load the YAML, then apply overrides such as ``train.lr_head=0.002``."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    for item in overrides or []:
        key, _, value = item.partition("=")
        if not _:
            raise ValueError(f"Invalid override (expected key=value): {item!r}")
        node = raw
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _coerce(value.strip())

    return Config(raw)

"""Configuration loading: YAML defaults + optional override file + dotted CLI overrides.

The merged config is hashed so every experiment can record exactly which settings it used.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict: ``override`` values replace ``base`` values, recursing into dicts."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``cfg['a']['b'] = value`` for ``dotted='a.b'``; unknown keys are an error."""
    *parents, leaf = dotted.split(".")
    node = cfg
    for key in parents:
        if key not in node or not isinstance(node[key], dict):
            raise KeyError(f"Unknown config section: {dotted}")
        node = node[key]
    if leaf not in node:
        raise KeyError(f"Unknown config key: {dotted}")
    node[leaf] = value


def load_config(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load defaults, merge an optional experiment file, then apply dotted overrides."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path is not None:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    for dotted, value in (overrides or {}).items():
        set_dotted(cfg, dotted, value)
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable short hash of a config (key order does not matter)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve ``paths.<key>`` relative to the project root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_repos(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Read the repository list and validate the split assignment."""
    path = Path(path) if path else PROJECT_ROOT / "configs" / "repos.yaml"
    repos = yaml.safe_load(path.read_text(encoding="utf-8"))["repositories"]
    names = [r["name"] for r in repos]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate repository names in repos.yaml")
    for r in repos:
        if r["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"{r['name']}: invalid split {r['split']!r}")
    return repos

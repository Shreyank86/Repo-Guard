"""Every experiment writes ``outputs/runs/<experiment_id>/manifest.json`` recording what produced it.

Fields follow the spec's reproducibility list: experiment ID, git commit (+ dirty flag),
config and its hash, seed, dataset version, model/generator version, and output locations.
Existing run directories are never overwritten: a new ID gets a timestamp suffix.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from repoguard_v2.config import PROJECT_ROOT, config_hash, resolve_path


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return ""
    status = run("status", "--porcelain", "--", ".")
    return {"commit": run("rev-parse", "HEAD") or None, "branch": run("branch", "--show-current"),
            "dirty": bool(status), "uncommitted_files": len(status.splitlines())}


def file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def new_run_dir(cfg: dict[str, Any], experiment_id: str) -> Path:
    base = resolve_path(cfg, "runs_dir") / experiment_id
    if base.exists():
        base = base.with_name(f"{experiment_id}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    base.mkdir(parents=True)
    return base


def write_manifest(run_dir: Path, cfg: dict[str, Any], experiment_id: str, **extra: Any) -> Path:
    manifest = {
        "experiment_id": experiment_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "config_hash": config_hash(cfg),
        "config": cfg,
        "seed": cfg.get("seed"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        **extra,
    }
    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path

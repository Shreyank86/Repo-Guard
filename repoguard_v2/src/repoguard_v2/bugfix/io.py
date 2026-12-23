"""JSONL persistence helpers for bug-fixing cases and audit records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from repoguard_v2.bugfix.types import BugCase


def save_cases(cases: Iterable[BugCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c.to_json()) + "\n")


def load_cases(path: Path) -> list[BugCase]:
    out: list[BugCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(BugCase.from_json(json.loads(line)))
    return out


def save_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

"""Benchmark files: one JSONL per split plus a manifest with counts and hashes."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from repoguard_v2.types import Question, from_dict

BENCHMARK_VERSION = "rg2-bench-v1"


def save_benchmark(questions: list[Question], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"benchmark_version": BENCHMARK_VERSION, "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [q for q in questions if q.split == split]
        path = out_dir / f"{split}.jsonl"
        text = "".join(json.dumps(asdict(q)) + "\n" for q in rows)
        path.write_text(text, encoding="utf-8", newline="\n")
        manifest["splits"][split] = {
            "file": path.name, "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "questions": len(rows), "answerable": sum(q.answerable for q in rows),
            "repos": sorted({q.repo for q in rows}),
            "categories": dict(sorted(Counter(q.category for q in rows).items())),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_split(bench_dir: Path, split: str) -> list[Question]:
    path = bench_dir / f"{split}.jsonl"
    return [from_dict(Question, json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]

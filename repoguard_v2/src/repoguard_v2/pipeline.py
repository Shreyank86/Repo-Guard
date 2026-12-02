"""Glue between stages, with on-disk caching of the expensive intermediate artifacts.

Data layout (all under repoguard_v2/):
  data/repos/<repo>/                 pinned source snapshots (gitignored)
  data/indexes/<repo>/               AST index + chunks (gitignored, rebuildable)
  data/benchmark/<split>.jsonl       benchmark + manifest.json
  data/generations/<model>.jsonl     saved generator outputs (replayable)
  data/outcomes/<variant>/<split>.jsonl  outcome tables for the RL environment
  outputs/runs/<experiment_id>/      results, figures, manifests
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from repoguard_v2.benchmark.io import load_split
from repoguard_v2.config import PROJECT_ROOT, load_repos, resolve_path
from repoguard_v2.controller.outcomes import OutcomeTable, build_outcome_table
from repoguard_v2.indexing.index_store import RepoIndex, build_index
from repoguard_v2.llm.backends import make_generator, resolve_model_id
from repoguard_v2.logging_utils import get_logger
from repoguard_v2.retrieval.hybrid import HybridRetriever

log = get_logger()


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:80]


def load_indexes(cfg: dict[str, Any], rebuild: bool = False) -> dict[str, RepoIndex]:
    out = {}
    for r in load_repos():
        idx_dir = resolve_path(cfg, "indexes_dir") / r["name"]
        if rebuild or not (idx_dir / "index.json").exists():
            root = resolve_path(cfg, "repos_dir") / r["name"]
            if not root.exists():
                raise FileNotFoundError(f"{root} missing: run `repoguard2 fetch` first")
            idx = build_index(root, r["name"], cfg)
            if idx.commit != r["commit"]:
                raise RuntimeError(f"{r['name']}: checked-out commit {idx.commit} != pinned {r['commit']}")
            idx.save(idx_dir)
        out[r["name"]] = RepoIndex.load(idx_dir)
    return out


def generations_path(cfg: dict[str, Any], model_id: str) -> Path:
    return resolve_path(cfg, "generations_dir") / f"{slug(model_id)}.jsonl"


def variant_name(cfg: dict[str, Any], methods: tuple[str, ...], model_id: str) -> str:
    return slug(f"{'+'.join(methods)}__{model_id}__k{cfg['retrieval']['top_k']}")


def outcome_tables(cfg: dict[str, Any], split: str, methods: tuple[str, ...] | None = None,
                   indexes: dict[str, RepoIndex] | None = None, rebuild: bool = False) -> list[OutcomeTable]:
    """Load (or build and save) outcome tables for one split and retrieval configuration."""
    methods = tuple(methods or cfg["retrieval"]["methods"])
    model_id = resolve_model_id(cfg)
    path = PROJECT_ROOT / "data" / "outcomes" / variant_name(cfg, methods, model_id) / f"{split}.jsonl"
    if path.exists() and not rebuild:
        return [OutcomeTable.from_json(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]
    indexes = indexes or load_indexes(cfg)
    questions = load_split(resolve_path(cfg, "benchmark_dir"), split)
    gen = make_generator(cfg, generations_path(cfg, model_id))
    tables, retrievers, t0 = [], {}, time.time()
    for q in questions:
        if q.repo not in retrievers:
            retrievers[q.repo] = HybridRetriever(indexes[q.repo], cfg, methods)
        tables.append(build_outcome_table(q, indexes[q.repo], retrievers[q.repo], gen, cfg["retrieval"]["top_k"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(t.to_json()) + "\n" for t in tables), encoding="utf-8")
    log.info(f"built {len(tables)} outcome tables for {split} [{'+'.join(methods)}] in {time.time() - t0:.1f}s -> {path}")
    return tables

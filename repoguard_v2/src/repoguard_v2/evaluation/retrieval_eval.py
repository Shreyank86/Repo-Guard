"""Evaluate each retrieval method alone and fused, on labelled (query, relevant units) cases.

Case format (v1 retrieval benchmark, reused as an *independent* label set because v2 did
not create it): {"repository_id", "query", "relevant_units": ["file::qualname"], "case_type",
"split_hint": "dev" | "test"}.

Retrieval has no trained parameters, so "dev" is used for any design choices and "test"
is reported; both are shown so the reader can see whether choices overfit dev.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.hybrid import HybridRetriever, base_id
from repoguard_v2.retrieval.metrics import ndcg_at_k, precision_at_k, reciprocal_rank, recall_at_k

CONFIGS: dict[str, tuple[str, ...]] = {
    "bm25": ("bm25",),
    "dense_lsa": ("dense",),
    "symbol": ("symbol",),
    "structural": ("structural",),
    "bm25+dense": ("bm25", "dense"),
    "hybrid_all": ("bm25", "dense", "symbol", "structural"),
    "hybrid_no_dense": ("bm25", "symbol", "structural"),
    "hybrid_no_symbol": ("bm25", "dense", "structural"),
}


def load_cases(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(cases: list[dict[str, Any]], indexes: dict[str, RepoIndex], cfg: dict[str, Any],
             k_values: tuple[int, ...] = (1, 5, 10)) -> list[dict[str, Any]]:
    rows = []
    for name, methods in CONFIGS.items():
        retrievers = {r: HybridRetriever(idx, cfg, methods) for r, idx in indexes.items()}
        per: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
        for case in cases:
            if case["repository_id"] not in retrievers:
                continue
            t0 = time.perf_counter()
            ev = retrievers[case["repository_id"]].search(case["query"], k=max(k_values))
            ms = (time.perf_counter() - t0) * 1000
            ranked = [base_id(e.chunk.chunk_id) for e in ev]
            rel = set(case["relevant_units"])
            m = {"mrr": reciprocal_rank(ranked, rel), "latency_ms": ms}
            for k in k_values:
                m[f"recall@{k}"] = recall_at_k(ranked, rel, k)
                m[f"precision@{k}"] = precision_at_k(ranked, rel, k)
                m[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
            for group in ("all", case["case_type"]):
                per[(case.get("split_hint", "all"), group)].append(m)
        for (split, group), ms in sorted(per.items()):
            row = {"config": name, "split": split, "case_type": group, "n": len(ms)}
            for key in ms[0]:
                row[key] = round(statistics.fmean(x[key] for x in ms), 4)
            rows.append(row)
    return rows


def to_markdown(rows: list[dict[str, Any]], split: str, group: str = "all") -> str:
    cols = ["config", "n", "recall@1", "recall@5", "recall@10", "precision@5", "mrr", "ndcg@10", "latency_ms"]
    sel = [r for r in rows if r["split"] == split and r["case_type"] == group]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in sel]
    return "\n".join(lines)

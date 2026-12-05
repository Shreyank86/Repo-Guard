r"""Hybrid retriever: run each enabled method independently, then fuse the rankings.

Reciprocal Rank Fusion (default):

    RRF(d) = sum_m 1 / (k + rank_m(d))        (k = 60, rank starts at 1)

RRF uses ranks only, so BM25 scores (unbounded), cosine similarities ([-1, 1]) and symbol
scores ([0, 1]) never need a common scale; that was an open problem in v1's weighted fusion.
The fused score is divided by its maximum possible value (all methods rank d first), giving
a value in [0, 1] that the risk features can use.

Deduplication: windows of the same over-long definition (``#part2``...) collapse to the
best-ranked one, so k evidence slots hold k different code units.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from repoguard_v2.analysis import QuestionAnalysis, analyse
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.bm25 import BM25
from repoguard_v2.retrieval.dense import LSAEncoder, SentenceTransformerEncoder
from repoguard_v2.retrieval.structured import structural_scores, symbol_scores
from repoguard_v2.retrieval.text import chunk_text_for_index
from repoguard_v2.types import Evidence

ALL_METHODS = ("bm25", "dense", "symbol", "structural")


def _is_test_path(path: str) -> bool:
    parts = path.lower().split("/")
    return any(p in ("tests", "test", "testing") for p in parts[:-1]) or parts[-1].startswith("test_")


def base_id(chunk_id: str) -> str:
    return chunk_id.split("#part", 1)[0]


class HybridRetriever:
    def __init__(self, index: RepoIndex, cfg: dict[str, Any], methods: tuple[str, ...] | None = None) -> None:
        rcfg = cfg["retrieval"]
        self.index = index
        self.methods = tuple(methods or rcfg["methods"])
        unknown = set(self.methods) - set(ALL_METHODS)
        if unknown:
            raise ValueError(f"Unknown retrieval methods: {unknown}")
        self.fusion, self.rrf_k = rcfg["fusion"], rcfg["rrf_k"]
        self.exclude_tests = rcfg["exclude_tests_by_default"]
        self.ids = [c.chunk_id for c in index.chunks]
        docs = [chunk_text_for_index(c.header, c.text) for c in index.chunks]
        self.bm25 = BM25(docs) if "bm25" in self.methods else None
        self.dense = None
        if "dense" in self.methods:
            d = rcfg["dense"]
            self.dense = (SentenceTransformerEncoder(docs) if d["backend"] == "sentence_transformers"
                          else LSAEncoder(docs, dim=d["dim"]))

    # ---- per-method rankings ----------------------------------------------------
    def method_scores(self, question: str, qa: QuestionAnalysis | None = None) -> dict[str, dict[str, float]]:
        qa = qa or analyse(question)
        out: dict[str, dict[str, float]] = {}
        if self.bm25 is not None:
            out["bm25"] = _top(self.ids, self.bm25.scores(question))
        if self.dense is not None:
            out["dense"] = _top(self.ids, self.dense.scores(question))
        if "symbol" in self.methods:
            out["symbol"] = symbol_scores(self.index, qa)
        if "structural" in self.methods:
            out["structural"] = structural_scores(self.index, qa)
        return out

    def search(self, question: str, k: int = 5, qa: QuestionAnalysis | None = None) -> list[Evidence]:
        qa = qa or analyse(question)
        per_method = self.method_scores(question, qa)
        keep_tests = qa.mentions_tests or not self.exclude_tests
        fused: dict[str, float] = {}
        for scores in per_method.values():
            ranked = [cid for cid, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s > 0
                      and (keep_tests or not _is_test_path(self.index.chunk(cid).file))]
            if self.fusion == "rrf":
                for r, cid in enumerate(ranked, start=1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + r)
            else:  # weighted: min-max normalise each method, then average
                vals = np.array([scores[c] for c in ranked]) if ranked else np.array([])
                lo, hi = (vals.min(), vals.max()) if len(vals) else (0, 1)
                for cid in ranked:
                    fused[cid] = fused.get(cid, 0.0) + (scores[cid] - lo) / ((hi - lo) or 1.0)
        n = max(1, len(per_method))
        max_possible = n / (self.rrf_k + 1) if self.fusion == "rrf" else n
        seen_base: set[str] = set()
        evidence: list[Evidence] = []
        for cid, s in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0])):
            b = base_id(cid)
            if b in seen_base:
                continue
            seen_base.add(b)
            evidence.append(Evidence(
                evidence_id=f"E{len(evidence) + 1}",
                chunk=self.index.chunk(cid),
                score=round(min(1.0, s / max_possible), 6),
                method_scores={m: round(float(sc.get(cid, 0.0)), 4) for m, sc in per_method.items()},
            ))
            if len(evidence) == k:
                break
        return evidence


def inspect_expand(evidence: list[Evidence], index: RepoIndex, max_extra: int = 3) -> list[Evidence]:
    """INSPECT: add the structural neighbourhood of the top evidence chunk.

    Neighbours = the enclosing class (context for a method), then callers and callees of the
    top symbol. They inherit a score slightly below the chunk they expand from.
    """
    if not evidence or not evidence[0].chunk.symbol:
        return evidence
    top = evidence[0]
    sym = top.chunk.symbol
    chunk_for = {c.symbol: c for c in index.chunks if c.symbol and "#part" not in c.chunk_id}
    neighbours: list[str] = []
    for s in index.resolve(sym):
        if s.parent:
            neighbours.append(s.parent)
    neighbours += [e.caller for e in index.callers_of(sym)][:2]
    neighbours += [e.callee for e in index.callees_of(sym) if e.callee][:2]
    have = {base_id(e.chunk.chunk_id) for e in evidence}
    out = list(evidence)
    for q in dict.fromkeys(neighbours):
        c = chunk_for.get(q)
        if c is None or c.chunk_id in have or len(out) >= len(evidence) + max_extra:
            continue
        have.add(c.chunk_id)
        out.append(Evidence(f"E{len(out) + 1}", c, round(top.score * 0.9, 6), {"inspect": 1.0}))
    return out


def _top(ids: list[str], scores: np.ndarray, limit: int = 100) -> dict[str, float]:
    if not len(scores):
        return {}
    order = np.argsort(-scores)[:limit]
    return {ids[i]: float(scores[i]) for i in order if scores[i] > 0}

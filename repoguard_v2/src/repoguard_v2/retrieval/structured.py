"""Symbol-based and structural (AST / call-graph) retrieval.

Symbol retrieval: resolve identifiers named in the question against the symbol table.
Exact resolutions score 1.0; close-but-different names (``repit`` vs ``repeat``) score
their string similarity x 0.8, so a near-miss never outranks a real match.

Structural retrieval: follow repository structure from the resolved symbol according to the
question intent: callers / callees via the call graph, module-level import blocks, the
enclosing class of a method, and the files the question names.
"""

from __future__ import annotations

import difflib

from repoguard_v2.analysis import QuestionAnalysis
from repoguard_v2.indexing.index_store import RepoIndex


def best_near_match(index: RepoIndex, ref: str) -> tuple[str | None, float]:
    """Closest existing short name to ``ref`` (used for near-miss detection)."""
    tail = ref.rsplit(".", 1)[-1]
    names = index.all_names()
    if not names:
        return None, 0.0
    best = max(names, key=lambda n: difflib.SequenceMatcher(None, tail.lower(), n.lower()).ratio())
    return best, difflib.SequenceMatcher(None, tail.lower(), best.lower()).ratio()


def symbol_scores(index: RepoIndex, qa: QuestionAnalysis) -> dict[str, float]:
    # For "who calls X" the answer is X's callers, not X itself; ranking X first (as symbol
    # retrieval would) pushed the real answers down on the dev split (Recall@1 0.55 -> 0.05).
    if qa.intent == "callers":
        return {}
    by_symbol: dict[str, list[str]] = {}
    for c in index.chunks:
        if c.symbol:
            by_symbol.setdefault(c.symbol, []).append(c.chunk_id)
    out: dict[str, float] = {}
    for ref in qa.symbols:
        hits = index.resolve(ref)
        if hits:
            for s in hits:
                for cid in by_symbol.get(s.qualname, []):
                    out[cid] = max(out.get(cid, 0.0), 1.0 / len(hits) ** 0.5)
            continue
        near, sim = best_near_match(index, ref)
        if near and sim >= 0.75:
            for s in index.resolve(near):
                for cid in by_symbol.get(s.qualname, []):
                    out[cid] = max(out.get(cid, 0.0), 0.8 * sim)
    return out


def structural_scores(index: RepoIndex, qa: QuestionAnalysis) -> dict[str, float]:
    chunks_of: dict[str, list[str]] = {}
    module_chunks: dict[str, list[str]] = {}
    for c in index.chunks:
        if c.symbol:
            chunks_of.setdefault(c.symbol, []).append(c.chunk_id)
        if c.kind == "module":
            module_chunks.setdefault(c.file, []).append(c.chunk_id)
    out: dict[str, float] = {}

    def add(ids: list[str], score: float) -> None:
        for cid in ids:
            out[cid] = max(out.get(cid, 0.0), score)

    resolved = [s for ref in qa.symbols for s in index.resolve(ref)]
    for s in resolved:
        if qa.intent == "callers":
            for e in index.callers_of(s.qualname):
                add(chunks_of.get(e.caller, []), 1.0)
        elif qa.intent == "calls":
            add(chunks_of.get(s.qualname, []), 1.0)
            for e in index.callees_of(s.qualname):
                add(chunks_of.get(e.callee, []), 0.7)
        elif qa.intent == "import":
            add(module_chunks.get(s.file, []), 1.0)
        if s.parent:  # the enclosing class gives a method its context
            add(chunks_of.get(s.parent, []), 0.5)
    for f in qa.files:
        if qa.intent == "import":
            add(module_chunks.get(f, []), 1.0)
        add([c.chunk_id for c in index.chunks if c.file == f], 0.4)
    return out

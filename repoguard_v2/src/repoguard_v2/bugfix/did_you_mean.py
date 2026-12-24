"""'Did you mean' suggestion engine combining spelling and docstring/name similarity.

Behaviour rules:
* If a referenced symbol exists in the repository index, return exact status (no suggestion needed).
* If not found, rank real symbols by a combination of:
    - name similarity (SequenceMatcher, reusing v2's near-miss metric)
    - semantic similarity between the user's words and symbol names + docstrings
      (uses sentence-transformers if requested and installed; otherwise deterministic
      offline TF-IDF cosine similarity over identifier-split tokens + docstrings)
* Return at most 3 candidates, each with qualname, file, line range, and one-line summary.
* Below ``min_threshold``, return status ``"no_match"`` and an empty candidate list.
* Suggestions NEVER silently assume or rewrite the query; the developer must confirm.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.types import Symbol

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "the", "a", "an", "in", "on", "of", "to", "for", "with", "and", "or", "is", "are",
    "was", "were", "be", "been", "this", "that", "it", "from", "by", "at", "as", "but",
    "not", "no", "if", "when", "can", "could", "would", "should", "my", "our", "i", "we",
    "bug", "fix", "error", "broken", "wrong", "output", "fails", "failing", "check", "please",
    "function", "method", "file", "code", "seems", "something", "unexpected", "what", "why",
})


@dataclass
class SuggestionCandidate:
    qualname: str
    name: str
    kind: str
    file: str
    start_line: int
    end_line: int
    summary: str
    name_score: float
    semantic_score: float
    combined_score: float

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuggestionResult:
    query_symbol: str
    status: str  # "found" | "suggest" | "no_match"
    candidates: list[SuggestionCandidate]
    message: str
    semantic_backend: str
    requires_confirmation: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "query_symbol": self.query_symbol,
            "status": self.status,
            "candidates": [c.to_json() for c in self.candidates],
            "message": self.message,
            "semantic_backend": self.semantic_backend,
            "requires_confirmation": self.requires_confirmation,
        }


def _split_tokens(text: str) -> list[str]:
    spaced = _CAMEL_RE.sub(r"\1 \2", text).replace("_", " ").replace(".", " ")
    return [t for t in _WORD_RE.findall(spaced.lower()) if len(t) > 1 and t not in _STOPWORDS]


def _symbol_text(s: Symbol) -> str:
    parts = [s.name, s.qualname.split(".")[-1], " ".join(s.params), s.doc]
    return " ".join(p for p in parts if p)


def _name_similarity(query: str, sym: Symbol) -> float:
    tail = query.rsplit(".", 1)[-1].lower()
    short = sym.name.lower()
    full_sim = difflib.SequenceMatcher(None, tail, short).ratio()
    # Also compare normalized without underscores (e.g., parse_env vs parseenv)
    flat_sim = difflib.SequenceMatcher(None, tail.replace("_", ""), short.replace("_", "")).ratio()
    return max(full_sim, flat_sim)


class _TfidfSemanticScorer:
    """Deterministic offline TF-IDF cosine scorer over symbol names, params, and docstrings."""

    name = "tfidf-offline"

    def __init__(self, symbols: list[Symbol]) -> None:
        self.docs = [Counter(_split_tokens(_symbol_text(s))) for s in symbols]
        n = max(1, len(self.docs))
        df: Counter[str] = Counter()
        for d in self.docs:
            for tok in d:
                df[tok] += 1
        self.idf = {tok: math.log((n + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}
        self.doc_norms = [
            math.sqrt(sum((cnt * self.idf[tok]) ** 2 for tok, cnt in d.items())) or 1.0
            for d in self.docs
        ]

    def score(self, query_text: str) -> list[float]:
        q_counts = Counter(_split_tokens(query_text))
        if not q_counts:
            return [0.0] * len(self.docs)
        q_weights = {t: c * self.idf.get(t, 1.0) for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0
        scores: list[float] = []
        for d, d_norm in zip(self.docs, self.doc_norms):
            dot = sum(w * (d[t] * self.idf[t]) for t, w in q_weights.items() if t in d)
            scores.append(dot / (q_norm * d_norm))
        return scores


class _SentenceTransformerScorer:
    """Optional neural embedding scorer when sentence-transformers is installed locally."""

    def __init__(self, symbols: list[Symbol], model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        self.name = f"sentence-transformers:{model_name}"
        self._np = np
        self._model = SentenceTransformer(model_name)
        texts = [_symbol_text(s) for s in symbols]
        self._vecs = self._model.encode(texts, normalize_embeddings=True) if texts else np.zeros((0, 1))

    def score(self, query_text: str) -> list[float]:
        if len(self._vecs) == 0:
            return []
        qv = self._model.encode([query_text], normalize_embeddings=True)[0]
        raw = self._vecs @ qv
        return [max(0.0, float(x)) for x in raw]


def _is_test_path(rel_path: str) -> bool:
    """Return True if a repository-relative path belongs to tests, benchmarks, or examples."""
    norm = rel_path.replace("\\", "/").lower()
    parts = norm.split("/")
    filename = parts[-1]
    dir_parts = parts[:-1]
    skip_dirs = {"test", "tests", "testing", "benchmark", "benchmarks", "example", "examples", "docs"}
    if any(p in skip_dirs for p in dir_parts):
        return True
    if filename in ("conftest.py", "setup.py"):
        return True
    if filename.startswith("test_") or filename.endswith("_test.py") or filename == "test.py":
        return True
    return False


class DidYouMeanEngine:
    """Ranks up to 3 candidate production symbols when a named symbol cannot be resolved."""

    def __init__(
        self,
        index: RepoIndex,
        use_embeddings: bool = False,
        embedding_model: str = "all-MiniLM-L6-v2",
        name_weight: float = 0.65,
        semantic_weight: float = 0.35,
        min_threshold: float = 0.48,
        max_candidates: int = 3,
    ) -> None:
        self.index = index
        self.symbols = [
            s
            for s in index.symbols
            if s.kind in ("function", "method", "class") and not _is_test_path(s.file)
        ]
        self.name_weight = name_weight
        self.semantic_weight = semantic_weight
        self.min_threshold = min_threshold
        self.max_candidates = min(3, max_candidates)
        if use_embeddings:
            try:
                self._scorer: Any = _SentenceTransformerScorer(self.symbols, embedding_model)
            except Exception:
                self._scorer = _TfidfSemanticScorer(self.symbols)
        else:
            self._scorer = _TfidfSemanticScorer(self.symbols)

    @property
    def backend_name(self) -> str:
        return self._scorer.name

    def lookup(self, query_symbol: str, query_context: str = "") -> SuggestionResult:
        """Check whether ``query_symbol`` exists; if not, suggest up to 3 close candidates."""
        cleaned = query_symbol.strip().strip("`").removesuffix("()")
        if cleaned:
            prod_hits = [s for s in self.index.resolve(cleaned) if not _is_test_path(s.file)]
            if prod_hits:
                return SuggestionResult(
                    query_symbol=cleaned,
                    status="found",
                    candidates=[],
                    message=f"Found `{cleaned}` in the repository index.",
                    semantic_backend=self.backend_name,
                    requires_confirmation=False,
                )

        if not self.symbols:
            return SuggestionResult(
                query_symbol=cleaned,
                status="no_match",
                candidates=[],
                message=f"`{cleaned}` was not found, and the repository index has no symbols to compare.",
                semantic_backend=self.backend_name,
                requires_confirmation=False,
            )

        sem_query = f"{cleaned} {query_context}".strip()
        sem_scores = self._scorer.score(sem_query)

        ranked: list[SuggestionCandidate] = []
        seen_qual: set[str] = set()
        for sym, sem_s in zip(self.symbols, sem_scores):
            if sym.qualname in seen_qual:
                continue
            seen_qual.add(sym.qualname)
            n_s = _name_similarity(cleaned, sym) if cleaned else 0.0
            # Blend spelling and meaning; also let a very strong name match OR strong semantic match qualify.
            if cleaned:
                combined = self.name_weight * n_s + self.semantic_weight * sem_s
                # Boost near-exact typos so a 1-char typo still clearly passes threshold even with no docstring
                combined = max(combined, 0.90 * n_s, 0.85 * sem_s)
            else:
                combined = sem_s
            if combined < self.min_threshold:
                continue
            summary = sym.doc.strip() if sym.doc.strip() else f"{sym.kind} taking ({', '.join(sym.params)})"
            ranked.append(
                SuggestionCandidate(
                    qualname=sym.qualname,
                    name=sym.name,
                    kind=sym.kind,
                    file=sym.file,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    summary=summary,
                    name_score=round(n_s, 4),
                    semantic_score=round(sem_s, 4),
                    combined_score=round(combined, 4),
                )
            )

        ranked.sort(key=lambda c: c.combined_score, reverse=True)
        top = ranked[: self.max_candidates]
        if not top:
            return SuggestionResult(
                query_symbol=cleaned,
                status="no_match",
                candidates=[],
                message=f"`{cleaned}` was not found, and nothing in this repository closely matches it.",
                semantic_backend=self.backend_name,
                requires_confirmation=False,
            )

        lines = [f"`{cleaned}` was not found. Did you mean one of these? Please confirm before I continue:"]
        for i, c in enumerate(top, 1):
            lines.append(f"{i}. `{c.qualname}` (`{c.file}:{c.start_line}`) — {c.summary}")
        return SuggestionResult(
            query_symbol=cleaned,
            status="suggest",
            candidates=top,
            message="\n".join(lines),
            semantic_backend=self.backend_name,
            requires_confirmation=True,
        )

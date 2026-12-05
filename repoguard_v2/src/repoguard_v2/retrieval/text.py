"""Code-aware tokenisation shared by the lexical and dense retrievers.

``run_pending`` -> run_pending, run, pending;  ``TTLCache`` -> ttlcache, ttl, cache.
Keeping both the whole identifier and its parts lets exact names score highest while
natural-language words still match.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOPWORDS = frozenset(
    "a an the of to in on for and or is are be by with what which where who how does do it its "
    "this that from as at into give show find me i my".split()
)


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for word in _WORD.findall(text):
        low = word.lower()
        parts = [p.lower() for piece in word.split("_") for p in _CAMEL.findall(piece)]
        if low not in STOPWORDS:
            out.append(low)
        if len(parts) > 1:
            out.extend(p for p in parts if p not in STOPWORDS and len(p) > 1)
    return out


def chunk_text_for_index(header: str, text: str) -> str:
    return f"{header}\n{text}"

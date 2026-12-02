r"""BM25 (Okapi) lexical retrieval.

For query terms q_i and document D:

    score(D) = sum_i IDF(q_i) * f(q_i, D) * (k1 + 1) / (f(q_i, D) + k1 * (1 - b + b * |D| / avgdl))
    IDF(q)   = ln(1 + (N - n(q) + 0.5) / (n(q) + 0.5))

f = term frequency in D, |D| = document length in tokens, avgdl = mean length,
N = number of documents, n(q) = documents containing q.
k1 (=1.5) controls term-frequency saturation, b (=0.75) controls length normalisation.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from repoguard_v2.retrieval.text import tokenize


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avgdl = float(self.lens.mean()) if len(docs) else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.postings.setdefault(t, []).append(i)

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        for term in set(tokenize(query)):
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for i in self.postings[term]:
                f = self.tfs[i][term]
                norm = self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
                out[i] += idf * f * (self.k1 + 1) / (f + norm)
        return out

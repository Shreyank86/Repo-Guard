r"""Dense retrieval.

Default backend: Latent Semantic Analysis (LSA), fully offline with numpy.

1. Build the TF-IDF matrix X (documents x terms), rows L2-normalised.
2. Truncated SVD: X ~= U_k S_k V_k^T, keeping the k largest singular values.
3. Document embeddings: rows of U_k S_k. A query q (TF-IDF row) is folded in as q V_k.
4. Score = cosine similarity in the k-dimensional latent space.

LSA maps co-occurring terms ("timezone", "tz", "pytz") close together, so it can match a
query that shares no exact token with the code. It is a weaker semantic model than a neural
code embedder, but needs no download. ``sentence_transformers`` is supported as an optional
backend when that package and a model are already available.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from repoguard_v2.retrieval.text import tokenize


class LSAEncoder:
    def __init__(self, docs: list[str], dim: int = 128, min_df: int = 1) -> None:
        tfs = [Counter(tokenize(d)) for d in docs]
        df: Counter[str] = Counter()
        for tf in tfs:
            df.update(tf.keys())
        self.vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}
        n = len(docs)
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = math.log((1 + n) / (1 + df[t])) + 1.0
        x = np.vstack([self._tfidf(tf) for tf in tfs]) if docs else np.zeros((0, len(self.vocab)))
        k = max(1, min(dim, min(x.shape) - 1)) if min(x.shape) > 1 else 1
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        self.components = vt[:k].T                     # terms x k
        self.doc_vecs = _normalise(u[:, :k] * s[:k])

    def _tfidf(self, tf: Counter[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for t, c in tf.items():
            if t in self.vocab:
                v[self.vocab[t]] = (1 + math.log(c)) * self.idf[self.vocab[t]]
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def scores(self, query: str) -> np.ndarray:
        q = _normalise((self._tfidf(Counter(tokenize(query))) @ self.components)[None, :])[0]
        return self.doc_vecs @ q


class SentenceTransformerEncoder:
    """Optional neural backend. Raises ImportError if the package is not installed."""

    def __init__(self, docs: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415 (optional dep)

        self.model = SentenceTransformer(model_name)
        self.doc_vecs = self.model.encode(docs, normalize_embeddings=True)

    def scores(self, query: str) -> np.ndarray:
        return self.doc_vecs @ self.model.encode([query], normalize_embeddings=True)[0]


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n

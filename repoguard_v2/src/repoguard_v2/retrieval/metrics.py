r"""Ranking metrics. ``ranked`` = retrieved ids in order; ``relevant`` = gold ids.

Recall@K    = |relevant in top K| / |relevant|
Precision@K = |relevant in top K| / K
MRR         = mean over queries of 1 / rank of the first relevant item (0 if none in the list)
nDCG@K      = DCG@K / IDCG@K,  DCG@K = sum_{i<=K} rel_i / log2(i + 1)  (binary relevance)
"""

from __future__ import annotations

import math


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else float("nan")


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else float("nan")

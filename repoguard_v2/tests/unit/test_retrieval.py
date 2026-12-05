import math

import pytest

from repoguard_v2.analysis import analyse
from repoguard_v2.retrieval.bm25 import BM25
from repoguard_v2.retrieval.dense import LSAEncoder
from repoguard_v2.retrieval.hybrid import HybridRetriever, base_id
from repoguard_v2.retrieval.metrics import ndcg_at_k, precision_at_k, reciprocal_rank, recall_at_k
from repoguard_v2.retrieval.text import tokenize


def test_tokenize_splits_identifiers():
    toks = tokenize("TTLCache run_pending")
    assert {"ttlcache", "ttl", "cache", "run_pending", "run", "pending"} <= set(toks)


def test_analyse_question():
    qa = analyse("Which file defines the `Job` class in `src/minipkg/core.py`?")
    assert qa.symbols == ["Job"] and qa.files == ["src/minipkg/core.py"] and qa.intent == "file"
    assert analyse("Which functions call `every`?").intent == "callers"
    assert analyse("What parameters does `Job.at` accept?").intent == "parameter"
    assert analyse("When will the next job finish in my deployed process?").runtime_cue


def test_bm25_prefers_matching_doc():
    bm = BM25(["def slugify(text): pass", "class Scheduler: pass", "unrelated words here"])
    s = bm.scores("slugify text")
    assert s.argmax() == 0 and s[2] == 0


def test_lsa_scores_shape_and_rank():
    enc = LSAEncoder(["cache ttl expire", "slug text separator", "cache size limit"], dim=2)
    s = enc.scores("ttl cache")
    assert s.shape == (3,) and s.argmax() in (0, 2)


def test_metrics():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, {"b", "z"}, 2) == 0.5
    assert precision_at_k(ranked, {"b"}, 2) == 0.5
    assert reciprocal_rank(ranked, {"c"}) == pytest.approx(1 / 3)
    assert ndcg_at_k(ranked, {"a"}, 3) == 1.0
    assert math.isnan(recall_at_k(ranked, set(), 2))


@pytest.mark.parametrize("methods", [("bm25",), ("dense",), ("symbol",), ("bm25", "dense", "symbol", "structural")])
def test_each_method_finds_definition(mini_index, cfg, methods):
    r = HybridRetriever(mini_index, cfg, methods)
    ev = r.search("Where is the `slugify` function defined?", k=5)
    assert any(e.chunk.symbol == "minipkg.util.slugify" for e in ev)
    assert all(0.0 <= e.score <= 1.0 for e in ev)
    assert [e.evidence_id for e in ev] == [f"E{i}" for i in range(1, len(ev) + 1)]


def test_structural_finds_callers_and_excludes_tests(mini_index, cfg):
    r = HybridRetriever(mini_index, cfg, ("structural",))
    ev = r.search("Which functions call `Scheduler.every`?", k=5)
    assert ev[0].chunk.symbol == "minipkg.core.every"
    full = HybridRetriever(mini_index, cfg)
    # test files are excluded unless the question mentions tests
    assert all(not e.chunk.file.startswith("tests/") for e in full.search("every interval", k=10))
    assert any(e.chunk.file.startswith("tests/") for e in full.search("the test for every", k=10))


def test_dedup_parts():
    assert base_id("a.py::f#part2") == "a.py::f"

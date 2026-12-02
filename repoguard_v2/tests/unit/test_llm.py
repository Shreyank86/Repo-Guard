import pytest

from repoguard_v2.config import load_config
from repoguard_v2.llm.backends import CachedBackend, QwenBackend, SimulatedBackend, generation_key, make_generator
from repoguard_v2.llm.prompts import build_messages
from repoguard_v2.retrieval.hybrid import HybridRetriever
from repoguard_v2.verification.verifier import verify


@pytest.fixture()
def gen():
    return SimulatedBackend(load_config(overrides={"llm.mock": {"format_error_rate": 0.0, "near_miss_confusion": 1.0}}))


def test_prompt_contains_schema_and_evidence(mini_index, cfg):
    ev = HybridRetriever(mini_index, cfg).search("Where is `Job` defined?", k=2)
    msgs = build_messages("Where is `Job` defined?", "minipkg", ev)
    assert "insufficient_evidence" in msgs[0]["content"] and "[E1]" in msgs[1]["content"]
    assert "Passages" not in build_messages("q", "r", None)[1]["content"]


def test_evidence_mode_grounded_answer_verifies(gen, mini_index, cfg):
    q = "Which file defines the `Job` class?"
    ev = HybridRetriever(mini_index, cfg).search(q, k=5)
    out = gen.generate(q, "minipkg", ev)
    assert out.status == "answer" and out.format_ok and out.mode == "evidence"
    assert verify(out.claims, mini_index).overall == "VERIFIED"


def test_evidence_mode_parameters(gen, mini_index, cfg):
    q = "What parameters does `Job.at` accept?"
    out = gen.generate(q, "minipkg", HybridRetriever(mini_index, cfg).search(q, k=5))
    assert {c.parameter for c in out.claims} == {"time_str", "tz"}


def test_near_miss_is_conflated_and_refuted(gen, mini_index, cfg):
    q = "Where is the class `Jobb` defined?"
    out = gen.generate(q, "minipkg", HybridRetriever(mini_index, cfg).search(q, k=5))
    assert out.status == "answer" and verify(out.claims, mini_index).overall == "REFUTED"


def test_missing_symbol_without_near_match_refuses(gen, mini_index, cfg):
    q = "Where is `completely_unrelated_widget` defined?"
    out = gen.generate(q, "minipkg", HybridRetriever(mini_index, cfg).search(q, k=5))
    assert out.status == "insufficient_evidence" and out.claims == []


def test_direct_mode_guesses_without_evidence(gen):
    out = gen.generate("Where is `minipkg.util.slugify` defined?", "minipkg", None)
    assert out.mode == "direct" and out.claims[0].file == "minipkg/util.py"


def test_prose_format_errors_are_parsed():
    g = SimulatedBackend(load_config(overrides={"llm.mock": {"format_error_rate": 1.0, "near_miss_confusion": 0.0}}))
    out = g.generate("Where is `minipkg.util.slugify` defined?", "minipkg", None)
    assert not out.format_ok and out.claims  # prose fallback still extracted the claim


def test_cache_replays_exactly_and_fails_loudly(tmp_path, gen, mini_index, cfg):
    q = "Which file defines the `Job` class?"
    ev = HybridRetriever(mini_index, cfg).search(q, k=3)
    rec = CachedBackend(tmp_path / "g.jsonl", gen.model_id, gen)
    first = rec.generate(q, "minipkg", ev)
    replay = CachedBackend(tmp_path / "g.jsonl", gen.model_id)  # no inner generator
    again = replay.generate(q, "minipkg", ev)
    assert again.raw_text == first.raw_text and again.claims == first.claims and replay.hits == 1
    with pytest.raises(KeyError):
        replay.generate("another question", "minipkg", ev)
    assert generation_key("m", "r", q, ev) != generation_key("m", "r", q, ev[:1])


def test_qwen_backend_constructs_without_loading():
    b = QwenBackend(load_config())
    assert b._model is None and "Qwen2.5-Coder-3B" in b.model_id
    assert make_generator(load_config()).model_id.startswith("simulated")

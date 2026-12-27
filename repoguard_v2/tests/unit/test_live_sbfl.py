"""Unit tests for live SBFL call tracing, suspect ranking, and 3-suspect retry loop."""

from __future__ import annotations

from pathlib import Path

from repoguard_v2.bugfix.live_runner import LiveBugFixRunner
from repoguard_v2.bugfix.live_sbfl import (
    SBFLRunResult,
    TracedFunc,
    compute_sbfl_score,
    rank_suspects,
    run_project_pytest_sbfl_sandbox,
)
from repoguard_v2.config import load_config
from repoguard_v2.indexing.index_store import build_index
from repoguard_v2.llm.host import SimulatedHost, StreamChunk


def test_sbfl_ranks_buggy_helper_above_shared_caller(tmp_path: Path) -> None:
    proj = tmp_path / "repo"
    proj.mkdir()
    (proj / "app.py").write_text(
        "def entry(x: int) -> int:\n"
        "    if x > 0:\n"
        "        return helper_bug(x)\n"
        "    return helper_ok(x)\n\n"
        "def helper_bug(x: int) -> int:\n"
        "    return x - 1\n\n"
        "def helper_ok(x: int) -> int:\n"
        "    return x * 2\n",
        encoding="utf-8",
    )
    (proj / "test_app.py").write_text(
        "from app import entry\n\n"
        "def test_pos_1():\n    assert entry(2) == 3\n\n"
        "def test_pos_2():\n    assert entry(5) == 6\n\n"
        "def test_neg_1():\n    assert entry(-2) == -4\n\n"
        "def test_neg_2():\n    assert entry(-3) == -6\n\n"
        "def test_zero():\n    assert entry(0) == 0\n",
        encoding="utf-8",
    )
    idx = build_index(proj, "demo", load_config())
    sbfl = run_project_pytest_sbfl_sandbox(proj)
    assert sbfl.ok
    assert len(sbfl.failed) == 2
    assert len(sbfl.passed) == 3

    suspects = rank_suspects(sbfl, idx, formula="ochiai", max_suspects=3)
    assert suspects, "expected ranked suspects"
    # helper_bug runs in 2F/0P (Ochiai = 1.0) -> MUST be #1!
    assert suspects[0].qualname.endswith("helper_bug")
    assert suspects[0].ef == 2 and suspects[0].ep == 0
    assert compute_sbfl_score(2, 0, 2, 3, "ochiai") == 1.0


def test_sbfl_first_tries_up_to_3_suspects_with_1_retry_each(tmp_path: Path) -> None:
    proj = tmp_path / "repo"
    proj.mkdir()
    (proj / "ops.py").write_text(
        "def f1(x: int) -> int:\n    return x + 0\n\n"
        "def f2(x: int) -> int:\n    return f1(x) + 0\n\n"
        "def f3(x: int) -> int:\n    return f2(x) - 1\n",
        encoding="utf-8",
    )
    (proj / "test_ops.py").write_text(
        "from ops import f3\n\n"
        "def test_f3():\n    assert f3(2) == 3\n",
        encoding="utf-8",
    )
    idx = build_index(proj, "demo", load_config())

    seen_prompts: list[str] = []

    class AlwaysWrongHost(SimulatedHost):
        def stream_generate(self, messages, **kw):
            seen_prompts.append(messages[-1]["content"])
            # Produce a bad edit that does not fix the bug (keeps test failing)
            for name in ("f1", "f2", "f3"):
                if f"def {name}(" in messages[-1]["content"]:
                    raw = (
                        "STATUS: fix\nFILE: ops.py\nCAUSE: wrong try\n"
                        f"<<<<<<< SEARCH\n    return {('x + 0' if name == 'f1' else 'f1(x) + 0' if name == 'f2' else 'f2(x) - 1')}\n"
                        f"=======\n    return {('x + 99' if name == 'f1' else 'f1(x) + 99' if name == 'f2' else 'f2(x) + 99')}\n"
                        ">>>>>>> REPLACE"
                    )
                    yield StreamChunk(text=raw)
                    yield StreamChunk(done=True, prompt_tokens=10, completion_tokens=10)
                    return
            yield StreamChunk(text="STATUS: insufficient_evidence\nCAUSE: unknown")
            yield StreamChunk(done=True, prompt_tokens=10, completion_tokens=5)

    runner = LiveBugFixRunner(tmp_path / "no_ckpt")
    res = runner.run(
        bug_report="Tests are failing",
        project_root=proj,
        index=idx,
        has_tests=True,
        test_permission="allow",
        host=AlwaysWrongHost(delay_s=0.0),
    )
    # 3 suspects * 2 attempts (1 try + 1 retry each) = 6 calls max!
    assert len(seen_prompts) == 6
    assert res["outcome_badge"] == "declined"
    assert any(s.get("evidence_summary", {}).get("rejected_diff") for s in res["steps"])

"""Acceptance tests for live bug-fixing quality fixes (items 1-9)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from repoguard_v2.bugfix.live_edit import (
    LIVE_EDIT_PROMPT_VERSION,
    apply_search_replace_blocks,
    build_live_edit_messages,
    parse_live_edit_proposal,
)
from repoguard_v2.bugfix.live_runner import (
    LiveBugFixRunner,
    assemble_live_contexts,
    live_retrieve_primary,
    trace_failing_test_sources,
)
from repoguard_v2.bugfix.llm import BUGFIX_PROMPT_VERSION
from repoguard_v2.chat.router import extract_live_symbols, is_new_request
from repoguard_v2.config import load_config
from repoguard_v2.indexing.index_store import build_index
from repoguard_v2.llm.host import SimulatedHost, StreamChunk, trim_messages_to_budget
from repoguard_v2.retrieval.hybrid import HybridRetriever
from repoguard_v2.web_gui import GuiRuntime, build_gui_router


VALIDATORS_PROJECT = Path(
    r"c:\Users\shrey\Desktop\Project\Repo-Guard\repoguard_v2\outputs\gui\projects"
    r"\9c66a03d-8eff-4c5a-b8cb-22105b99326d"
)


def _validators_index_and_root():
    manifest = json.loads((VALIDATORS_PROJECT / "manifest.json").read_text(encoding="utf-8"))
    root = (VALIDATORS_PROJECT / manifest["base"]).resolve()
    from repoguard_v2.indexing.index_store import RepoIndex

    idx = RepoIndex.load(VALIDATORS_PROJECT / "index")
    return idx, root


def test_bugfix_v2_untouched_and_live_edit_version_separate() -> None:
    assert BUGFIX_PROMPT_VERSION == "bugfix-v2"
    assert LIVE_EDIT_PROMPT_VERSION == "bugfix-live-edit-v1"


def test_email_prompt_contains_complete_function_and_source_first() -> None:
    if not VALIDATORS_PROJECT.is_dir():
        return
    idx, root = _validators_index_and_root()
    cfg = load_config()
    retr = HybridRetriever(idx, cfg)
    bug = "email() accepts a username longer than 64 characters"

    assert "email" in extract_live_symbols(bug)
    primary_ev = live_retrieve_primary(bug, idx, retr, k=4)
    assert primary_ev, "expected retrieved chunks"
    assert primary_ev[0].chunk.file.replace("\\", "/") == "src/validators/email.py"
    assert primary_ev[0].chunk.symbol == "validators.email.email"

    code_ctx, related_ctx, primary_labels, related_labels, _ = assemble_live_contexts(
        primary_chunks=[e.chunk for e in primary_ev],
        failing_nodeids=[],
        index=idx,
        project_root=root,
    )
    # Full email() body including line 86 `re.fullmatch` MUST be present (not split at line 70!)
    assert "def email(" in code_ctx
    assert "len(username_part)" in code_ctx
    assert "re.fullmatch(" in code_ctx
    # Related code MUST NOT duplicate primary chunks
    assert not (set(primary_labels) & set(related_labels))
    assert "validators.email.email" not in related_ctx or "def email(" not in related_ctx


def test_domain_prompt_contains_relies_on_idna_mapping_callee_first() -> None:
    if not VALIDATORS_PROJECT.is_dir():
        return
    idx, root = _validators_index_and_root()
    cfg = load_config()
    retr = HybridRetriever(idx, cfg)
    bug = "domain() accepts IDNA mapped lookalike domains"

    primary_ev = live_retrieve_primary(bug, idx, retr, k=4)
    failing = ["tests/test_domain.py::test_returns_failed_validation_on_idna_mapped_lookalike[foo]"]
    traced = trace_failing_test_sources(failing, idx)
    assert any(c.symbol == "validators.domain.domain" for c in traced)

    code_ctx, related_ctx, primary_labels, related_labels, _ = assemble_live_contexts(
        primary_chunks=[e.chunk for e in primary_ev],
        failing_nodeids=failing,
        index=idx,
        project_root=root,
    )
    combined = code_ctx + "\n\n" + related_ctx
    assert "def _relies_on_idna_mapping(" in combined
    assert "normalize(\"NFKC\", value)" in combined
    assert not (set(primary_labels) & set(related_labels))


def test_safe_trimming_never_cuts_target_function() -> None:
    target_fn = (
        "FILE: src/validators/email.py  (lines 11-101, symbol: validators.email.email)\n"
        "```python\n"
        "def email(value):\n"
        + "    # docstring line\n" * 40
        + "    if len(username_part) > 128:\n"
        + "        return False\n"
        + "    return re.fullmatch(r'^[a-z]+$', username_part)\n"
        + "```"
    )
    other_fn = (
        "FILE: src/validators/other.py  (lines 1-50, symbol: validators.other.other)\n"
        "```python\n"
        + "def other():\n    pass\n" * 40
        + "```"
    )
    related_fn = (
        "FILE: src/validators/helper.py  (lines 1-50, symbol: validators.helper.h)\n"
        "```python\n"
        + "def h():\n    return 1\n" * 80
        + "```"
    )
    msgs = build_live_edit_messages(
        bug_report="email() accepts usernames longer than 64 characters",
        code_context=target_fn + "\n\n" + other_fn,
        related_context=related_fn,
        test_output="\n".join(f"FAILED test_{i}.py::test_x - AssertionError" for i in range(60)),
    )
    trimmed, did_trim, notice = trim_messages_to_budget(msgs, 700)
    assert did_trim is True
    assert "target function" in notice.lower()
    user_out = trimmed[-1]["content"]
    # Target function & bug report MUST stay completely intact!
    assert "Bug report:\nemail() accepts usernames longer than 64 characters" in user_out
    assert "def email(value):" in user_out
    assert "re.fullmatch(r'^[a-z]+$', username_part)" in user_out
    # Related code should be trimmed before primary target
    assert "def h():" not in user_out


def test_earlier_chat_history_absent_and_new_request_closes_investigation(tmp_path: Path) -> None:
    # 1. Router detects new unrelated request while waiting
    assert is_new_request(
        "Fix _relies_on_idna_mapping() returning False",
        prev_bug_report="email() accepts a username longer than 64 characters",
        awaiting_kind="ask",
    ) is True
    assert is_new_request(
        "Try with 'a'*65 + '@example.com'",
        prev_bug_report="email() accepts a username longer than 64 characters",
        awaiting_kind="ask",
    ) is False

    # 2. Verify earlier chat messages NEVER enter bug-fix model prompt
    seen_prompts: list[list[dict[str, str]]] = []

    class RecordingHost(SimulatedHost):
        def stream_generate(self, messages, **kw):
            seen_prompts.append(messages)
            yield from super().stream_generate(messages, **kw)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("app.py", "def apply_discount(total, discount):\n    return total - discount\n")

    app = FastAPI()
    rt = GuiRuntime(data_dir=tmp_path, host=RecordingHost(delay_s=0.0), demo_dir=tmp_path / "no_ckpt")
    app.include_router(build_gui_router(rt))
    client = TestClient(app)

    proj = client.post("/api/gui/projects", files={"archive": ("p.zip", buf.getvalue(), "application/zip")}).json()
    chat = client.post("/api/gui/chats", json={"title": "Test", "project_id": proj["id"]}).json()

    # Turn 1: unrelated chat message with a unique sentinel
    client.post(f"/api/gui/chats/{chat['id']}/messages", json={"content": "Hello about UNIQUE_SENTINEL_XYZ_999"})
    seen_prompts.clear()

    # Turn 2: bug-fix request (resume if DQN asks a clarifying question first)
    r = client.post(
        f"/api/gui/chats/{chat['id']}/messages",
        json={"content": "Fix apply_discount returning negative totals"},
    )
    if '"kind": "ask"' in r.text:
        client.post(
            f"/api/gui/chats/{chat['id']}/messages",
            json={"content": "AssertionError: apply_discount(10, 20) == -10 instead of 0"},
        )
    assert seen_prompts, "expected bugfix model call"
    joined = json.dumps(seen_prompts[0])
    assert "UNIQUE_SENTINEL_XYZ_999" not in joined


def test_live_edit_parser_and_exact_once_applier(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text(
        "def f(x):\n    return x - 1\n\ndef g(y):\n    return x - 1\n",
        encoding="utf-8",
    )
    # Duplicate SEARCH match -> MUST reject
    dup = parse_live_edit_proposal(
        "STATUS: fix\nFILE: calc.py\nCAUSE: bad op\n"
        "<<<<<<< SEARCH\n    return x - 1\n=======\n    return x + 1\n>>>>>>> REPLACE"
    )
    assert dup.status == "fix" and dup.format_ok
    ok, _, _, err = apply_search_replace_blocks(tmp_path, dup.edits)
    assert ok is False and "matched 2 times" in err

    # Unique SEARCH match with surrounding line -> succeeds & original file untouched!
    uniq = parse_live_edit_proposal(
        "STATUS: fix\nFILE: calc.py\nCAUSE: add instead of subtract\n"
        "<<<<<<< SEARCH\ndef f(x):\n    return x - 1\n=======\ndef f(x):\n    return x + 1\n>>>>>>> REPLACE"
    )
    ok, patched, diff, err = apply_search_replace_blocks(tmp_path, uniq.edits)
    assert ok is True, err
    assert "+    return x + 1" in diff
    assert "return x + 1" in patched["calc.py"]
    assert "def f(x):\n    return x - 1" in (tmp_path / "calc.py").read_text(encoding="utf-8")

    # Constant-indent match (e.g. model stripped uniform 4-space indent) -> succeeds uniquely!
    (tmp_path / "email_ex.py").write_text(
        "def email(v):\n    if len(v) > 128:\n        return False\n    return True\n",
        encoding="utf-8",
    )
    dedented = parse_live_edit_proposal(
        "STATUS: fix\nFILE: email_ex.py\nCAUSE: 64 limit\n"
        "<<<<<<< SEARCH\nif len(v) > 128:\n    return False\n=======\nif len(v) > 64:\n    return False\n>>>>>>> REPLACE"
    )
    ok2, patched2, diff2, err2 = apply_search_replace_blocks(tmp_path, dedented.edits)
    assert ok2 is True, err2
    assert "    if len(v) > 64:\n        return False" in patched2["email_ex.py"]
    assert "+    if len(v) > 64:" in diff2

    # Partial-line substring match -> MUST be rejected (whole lines only!)
    partial = parse_live_edit_proposal(
        "STATUS: fix\nFILE: email_ex.py\nCAUSE: partial line\n"
        "<<<<<<< SEARCH\nlen(v) > 128\n=======\nlen(v) > 64\n>>>>>>> REPLACE"
    )
    ok3, _, _, err3 = apply_search_replace_blocks(tmp_path, partial.edits)
    assert ok3 is False and "did not match" in err3


def test_one_repair_attempt_keeps_rejected_evidence_and_debug_dump(tmp_path: Path) -> None:
    proj = tmp_path / "repo"
    proj.mkdir()
    (proj / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (proj / "test_math_ops.py").write_text(
        "from math_ops import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    idx = build_index(proj, "demo", load_config())

    calls: list[str] = []

    class TwoAttemptHost(SimulatedHost):
        def stream_generate(self, messages, **kw):
            calls.append(messages[-1]["content"])
            if len(calls) == 1:
                raw = (
                    "STATUS: fix\nFILE: math_ops.py\nCAUSE: First wrong try\n"
                    "<<<<<<< SEARCH\n    return a - b\n=======\n    return a * b\n>>>>>>> REPLACE"
                )
            else:
                # Attempt 2 sees rejected diff!
                assert "Previous failed attempt:" in messages[-1]["content"]
                assert "a * b" in messages[-1]["content"]
                raw = (
                    "STATUS: fix\nFILE: math_ops.py\nCAUSE: Restored addition\n"
                    "<<<<<<< SEARCH\n    return a - b\n=======\n    return a + b\n>>>>>>> REPLACE"
                )
            yield StreamChunk(text=raw)
            yield StreamChunk(done=True, prompt_tokens=10, completion_tokens=10)

    dbg = tmp_path / "dbg"
    host = TwoAttemptHost(delay_s=0.0)
    runner = LiveBugFixRunner(tmp_path / "no_ckpt")
    res = runner.run(
        bug_report="Fix add() returning wrong result",
        project_root=proj,
        index=idx,
        has_tests=True,
        test_permission="allow",
        host=host,
        debug_dir=dbg,
    )
    if res["status"] == "waiting_user":
        res = runner.run(
            bug_report="Fix add() returning wrong result",
            project_root=proj,
            index=idx,
            has_tests=True,
            test_permission="allow",
            host=host,
            saved_state=res["state"],
            user_reply="AssertionError: add(2, 3) returned -1 instead of 5",
            debug_dir=dbg,
        )
    assert len(calls) == 2
    assert res["outcome_badge"] == "verified"
    assert any(s.get("evidence_summary", {}).get("rejected") for s in res["steps"])
    assert len(list(dbg.glob("*.json"))) == 2


def test_unrelated_failing_tests_returns_not_verified_with_counts(tmp_path: Path) -> None:
    proj = tmp_path / "repo"
    proj.mkdir()
    (proj / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n\n"
        "def unrelated() -> int:\n    return 0\n",
        encoding="utf-8",
    )
    (proj / "test_math_ops.py").write_text(
        "from math_ops import add, unrelated\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n"
        "def test_unrelated():\n    assert unrelated() == 999\n",
        encoding="utf-8",
    )
    idx = build_index(proj, "demo", load_config())

    class FixAddOnlyHost(SimulatedHost):
        def stream_generate(self, messages, **kw):
            raw = (
                "STATUS: fix\nFILE: math_ops.py\nCAUSE: Use + instead of -\n"
                "<<<<<<< SEARCH\n    return a - b\n=======\n    return a + b\n>>>>>>> REPLACE"
            )
            yield StreamChunk(text=raw)
            yield StreamChunk(done=True, prompt_tokens=10, completion_tokens=10)

    host = FixAddOnlyHost(delay_s=0.0)
    runner = LiveBugFixRunner(tmp_path / "no_ckpt")
    res = runner.run(
        bug_report="Fix add() returning wrong result",
        project_root=proj,
        index=idx,
        has_tests=True,
        test_permission="allow",
        host=host,
    )
    for _ in range(4):
        if res["status"] != "waiting_user":
            break
        res = runner.run(
            bug_report="Fix add() returning wrong result",
            project_root=proj,
            index=idx,
            has_tests=True,
            test_permission="allow",
            host=host,
            saved_state=res["state"],
            user_reply="AssertionError: add(2, 3) returned -1 instead of 5",
        )
    assert res["outcome_badge"] == "not_verified"
    assert "1 of 2" in res["warning_text"]
    assert "0 new failures" in res["warning_text"]
    assert "1 unrelated test(s) still fail" in res["warning_text"]

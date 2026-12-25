"""Unit tests for v3 safety gate, BugFixService interactive flow, and FastAPI SSE endpoints."""
#  7000 seconds for 900/1400
from __future__ import annotations

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from repoguard_v2.bugfix.api import build_v3_router
from repoguard_v2.bugfix.controller_baselines import with_verify_safety_gate
from repoguard_v2.bugfix.env import (
    ABSTAIN,
    ANSWER_FIX,
    DEFAULT_BUGFIX_CFG,
    VERIFY_FIX,
    BugFixEnv,
)
from repoguard_v2.bugfix.io import save_cases
from repoguard_v2.bugfix.outcomes import (
    BugFixOutcomeTable,
    FixOutcomeSlot,
    all_exact_slot_keys,
    save_outcome_tables,
)
from repoguard_v2.bugfix.service import BugFixService, resolve_risk
from repoguard_v2.bugfix.types import BugCase


def _dummy_table(ver_status: str = "fail", *, case_id: str = "c1", suggest_match: bool = False) -> BugFixOutcomeTable:
    out = "fixed" if ver_status == "pass" else "wrong_fix"

    def slot(k: str) -> FixOutcomeSlot:
        return FixOutcomeSlot(k, 400, False, False, True, ver_status, out, ver_status == "pass", f"ver={ver_status}")

    slots = {k: slot(k) for k in all_exact_slot_keys(include_suggest=suggest_match)}
    return BugFixOutcomeTable(
        case_id=case_id,
        repo="r1",
        split="test",
        unsolvable=(ver_status != "pass"),
        report_feats={
            "has_named_symbol": 1.0,
            "symbol_resolved": 0.0 if suggest_match else 1.0,
            "symbol_ambiguous": 0.0,
            "near_miss_score": 0.85 if suggest_match else 0.0,
            "has_named_file": 1.0,
            "named_file_exists": 1.0,
            "has_traceback_cue": 0.0 if suggest_match else 1.0,
            "has_test_name_cue": 1.0,
            "report_length_norm": 0.5,
        },
        search_feats={"retr_top1": 0.3 if suggest_match else 0.9, "retr_margin": 0.3, "method_agreement": 0.75, "evidence_has_symbol": 0.0 if suggest_match else 1.0, "evidence_count_norm": 0.5},
        inspect_feats={"retr_top1": 0.4 if suggest_match else 0.9, "retr_margin": 0.3, "method_agreement": 0.75, "evidence_has_symbol": 0.0 if suggest_match else 1.0, "evidence_count_norm": 0.75},
        test_feats={"test_has_traceback": 1.0, "test_is_assertion": 1.0, "test_is_runtime_err": 0.0},
        suggest_found_match=suggest_match,
        suggest_top_qualname="mod.fn" if suggest_match else "",
        suggest_candidates=[{"qualname": "mod.fn", "file": "mod.py", "name": "fn", "start_line": 1, "end_line": 3, "summary": "Test fn"}] if suggest_match else [],
        ask_gave_new_info=True,
        retrieved_hit_target=True,
        suggest_matches_target=suggest_match,
        suggest_confirmed_qualname="mod.fn" if suggest_match else "",
        slots=slots,
    )


def _dummy_service(tmp_path) -> BugFixService:
    data_dir = tmp_path / "data"
    (data_dir / "dataset").mkdir(parents=True)
    c1 = BugCase("c1", "r1", "test", "mod.py", "fn", 1, 3, "swap_op", "d", "def fn(): return 1\n", "def fn(): return 2\n", "test_m.py::test_a", ["test_m.py::test_b"], "test_m.py", "AssertionError", "In `mod.py`, `fn` fails.", "extra detail")
    c2 = BugCase("c2", "r1", "test", "mod.py", "fn", 1, 3, "swap_op", "d", "def fn(): return 1\n", "def fn(): return 2\n", "test_m.py::test_a", ["test_m.py::test_b"], "test_m.py", "AssertionError", "Bug in `fnn`.", "I meant fn.")
    save_cases([c1, c2], data_dir / "dataset" / "cases.jsonl")
    save_outcome_tables([_dummy_table("pass", case_id="c1"), _dummy_table("fail", case_id="c2", suggest_match=True)], data_dir / "real_outcomes_exact_bugfix-v2_qwen7b.jsonl")
    return BugFixService(data_dir=data_dir, demo_dir=tmp_path / "no_ckpt")


def test_verify_safety_gate_forces_verify_and_blocks_failed_patch():
    always_answer = lambda obs, mask, env: ANSWER_FIX
    gated = with_verify_safety_gate(always_answer, strict_min_lambda=1.0)

    # On fail: step 0 forces VERIFY_FIX, step 1 blocks ANSWER_FIX -> ABSTAIN!
    t_fail = _dummy_table("fail")
    env = BugFixEnv([t_fail], DEFAULT_BUGFIX_CFG)
    o = env.reset(t_fail, risk_lambda=1.0)
    a1 = gated(o, env.valid_mask(), env)
    assert a1 == VERIFY_FIX
    o2, _, done, _ = env.step(a1)
    assert not done
    a2 = gated(o2, env.valid_mask(), env)
    assert a2 == ABSTAIN

    # On pass: step 0 forces VERIFY_FIX, step 1 allows ANSWER_FIX!
    t_pass = _dummy_table("pass")
    o = env.reset(t_pass, risk_lambda=4.0)
    a1 = gated(o, env.valid_mask(), env)
    assert a1 == VERIFY_FIX
    o2, _, _, _ = env.step(a1)
    assert gated(o2, env.valid_mask(), env) == ANSWER_FIX

    # On Quick (0.5 < strict_min_lambda 1.0): ungated behavior preserved
    o = env.reset(t_fail, risk_lambda=0.5)
    assert gated(o, env.valid_mask(), env) == ANSWER_FIX


def test_resolve_risk_profiles():
    assert resolve_risk("quick") == ("quick", 0.5)
    assert resolve_risk("balanced") == ("balanced", 1.0)
    assert resolve_risk("strict") == ("strict", 4.0)
    assert resolve_risk(2.0)[1] == 2.0


def test_v3_api_demo_health_stream_and_honest_live_refusal(tmp_path):
    svc = _dummy_service(tmp_path)
    app = FastAPI()
    app.include_router(build_v3_router(svc))
    client = TestClient(app)

    h = client.get("/api/v3/health")
    assert h.status_code == 200
    body = h.json()
    assert body["mode_availability"]["demo"] is True
    assert body["mode_availability"]["live"] is False
    assert body["replay_mode"] == "exact"
    assert body["demo_cases_count"] == 2

    # Live mode refuses honestly instead of faking a model
    live = client.post("/api/v3/sessions", json={"mode": "live", "bug_report": "broken"})
    assert live.status_code == 503

    cases = client.get("/api/v3/demo/cases?split=test").json()["cases"]
    assert len(cases) == 2
    cid = cases[0]["case_id"]

    # Non-interactive demo run with search_test_verify
    created = client.post(
        "/api/v3/sessions",
        json={"mode": "demo", "case_id": cid, "policy": "search_test_verify", "risk": "strict", "interactive": False},
    )
    assert created.status_code == 201
    snap = created.json()
    sid = snap["session_id"]
    assert snap["status"] == "answered"
    assert snap["result"]["how_it_decided"]["risk_lambda"] == 4.0
    assert "No uncalibrated percentage" in snap["result"]["confidence_basis"]

    # SSE stream emits status, action, result, and done events
    sse = client.get(f"/api/v3/sessions/{sid}/stream")
    assert sse.status_code == 200
    assert "text/event-stream" in sse.headers["content-type"]
    assert "event: status" in sse.text
    assert "event: action" in sse.text
    assert "event: result" in sse.text
    assert "event: done" in sse.text

    # Compare endpoint returns all policies cleanly
    cmp = client.post("/api/v3/demo/compare", json={"case_id": cid, "risk": "balanced"})
    assert cmp.status_code == 200
    assert len(cmp.json()["policies"]) == 3


def test_interactive_ask_or_suggest_pauses_and_resumes(tmp_path):
    svc = _dummy_service(tmp_path)
    paused = svc.start_demo_session("c2", policy_name="rule_based", risk="balanced", interactive=True)
    assert paused.status == "suggesting"
    assert paused.pending_prompt is not None
    assert paused.pending_prompt["requires_confirmation"] is True
    assert 1 <= len(paused.pending_prompt["candidates"]) <= 3
    resumed = svc.respond_to_session(paused.session_id, reject_suggestion=True)

    guard = 0
    while resumed.status in ("asking", "suggesting") and guard < 4:
        guard += 1
        if resumed.status == "suggesting":
            resumed = svc.respond_to_session(resumed.session_id, reject_suggestion=True)
        else:
            resumed = svc.respond_to_session(resumed.session_id, answer="Failing test detail.")
    assert resumed.status in ("answered", "abstained", "failed")
    assert resumed.result is not None

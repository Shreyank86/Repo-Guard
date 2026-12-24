"""Unit tests for v3 safety gate, BugFixService interactive flow, and FastAPI SSE endpoints."""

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
from repoguard_v2.bugfix.outcomes import BugFixOutcomeTable, FixOutcomeSlot
from repoguard_v2.bugfix.service import BugFixService, resolve_risk


def _dummy_table(ver_status: str = "fail") -> BugFixOutcomeTable:
    out = "fixed" if ver_status == "pass" else "wrong_fix"

    def slot(k: str) -> FixOutcomeSlot:
        return FixOutcomeSlot(k, 400, False, False, True, ver_status, out, ver_status == "pass", f"ver={ver_status}")

    return BugFixOutcomeTable(
        case_id="c1",
        repo="r1",
        split="test",
        unsolvable=(ver_status != "pass"),
        report_feats={
            "has_named_symbol": 1.0,
            "symbol_resolved": 1.0,
            "symbol_ambiguous": 0.0,
            "near_miss_score": 0.0,
            "has_named_file": 1.0,
            "named_file_exists": 1.0,
            "has_traceback_cue": 1.0,
            "has_test_name_cue": 1.0,
            "report_length_norm": 0.5,
        },
        search_feats={"retr_top1": 0.9, "retr_margin": 0.3, "method_agreement": 0.75, "evidence_has_symbol": 1.0, "evidence_count_norm": 0.5},
        inspect_feats={"retr_top1": 0.9, "retr_margin": 0.3, "method_agreement": 0.75, "evidence_has_symbol": 1.0, "evidence_count_norm": 0.75},
        test_feats={"test_has_traceback": 1.0, "test_is_assertion": 1.0, "test_is_runtime_err": 0.0},
        suggest_found_match=False,
        suggest_top_qualname="",
        suggest_candidates=[],
        ask_gave_new_info=True,
        retrieved_hit_target=True,
        slots={"L0": slot("L0"), "L1_search": slot("L1_search"), "L2_search_test": slot("L2_search_test"), "L3_full": slot("L3_full")},
    )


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


def test_v3_api_demo_health_stream_and_honest_live_refusal():
    svc = BugFixService()
    app = FastAPI()
    app.include_router(build_v3_router(svc))
    client = TestClient(app)

    h = client.get("/api/v3/health")
    assert h.status_code == 200
    body = h.json()
    assert body["mode_availability"]["demo"] is True
    assert body["mode_availability"]["live"] is False
    assert body["demo_cases_count"] >= 50

    # Live mode refuses honestly instead of faking a model
    live = client.post("/api/v3/sessions", json={"mode": "live", "bug_report": "broken"})
    assert live.status_code == 503

    cases = client.get("/api/v3/demo/cases?split=test").json()["cases"]
    assert len(cases) >= 50
    cid = cases[0]["case_id"]

    # Non-interactive demo run with search_test_verify (always available even before DQN export)
    created = client.post(
        "/api/v3/sessions",
        json={"mode": "demo", "case_id": cid, "policy": "search_test_verify", "risk": "strict", "interactive": False},
    )
    assert created.status_code == 201
    snap = created.json()
    sid = snap["session_id"]
    assert snap["status"] in ("answered", "abstained", "failed")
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

    # Compare endpoint returns all policies cleanly (including real loaded DQN checkpoint!)
    cmp = client.post("/api/v3/demo/compare", json={"case_id": cid, "risk": "balanced"})
    assert cmp.status_code == 200
    pol_rows = cmp.json()["policies"]
    assert len(pol_rows) == 3
    if body["dqn_checkpoint_loaded"]:
        dqn_row = next(r for r in pol_rows if r["policy"] == "dqn")
        assert dqn_row["status"] in ("answered", "abstained", "failed")
        assert dqn_row["result"]["mode"] == "demo"
        assert dqn_row["result"]["how_it_decided"]["demo_eval_only"] is not None


def test_interactive_ask_or_suggest_pauses_and_resumes():
    svc = BugFixService()
    cases = svc.list_demo_cases(split="test")
    # Find a case where rule_based pauses on SUGGEST or ASK (misspelled / missing_detail)
    paused = None
    for row in cases:
        s = svc.start_demo_session(row["case_id"], policy_name="rule_based", risk="balanced", interactive=True)
        if s.status in ("asking", "suggesting"):
            paused = s
            break
    assert paused is not None, "Expected at least one held-out case to pause on ASK or SUGGEST"
    assert paused.pending_prompt is not None
    if paused.status == "suggesting":
        assert paused.pending_prompt["requires_confirmation"] is True
        assert 1 <= len(paused.pending_prompt["candidates"]) <= 3
        # Rejecting must continue safely without crashing or assuming silently
        resumed = svc.respond_to_session(paused.session_id, reject_suggestion=True)
    else:
        resumed = svc.respond_to_session(paused.session_id, answer="Extra failing traceback info.")

    # Complete any subsequent pause (e.g., SUGGEST followed by ASK)
    guard = 0
    while resumed.status in ("asking", "suggesting") and guard < 4:
        guard += 1
        if resumed.status == "suggesting":
            resumed = svc.respond_to_session(resumed.session_id, reject_suggestion=True)
        else:
            resumed = svc.respond_to_session(resumed.session_id, answer="Failing test detail.")
    assert resumed.status in ("answered", "abstained", "failed")
    assert resumed.result is not None

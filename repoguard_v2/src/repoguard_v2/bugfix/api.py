"""FastAPI v3 router: unified bug-fixing + review/explain API with SSE live streaming.

Endpoints under ``/api/v3``:
* ``GET  /api/v3/health``                     provenance, sandbox caps, risk profiles, mode status
* ``GET  /api/v3/demo/cases``                 held-out unseen-project real Qwen-7B cases
* ``POST /api/v3/sessions``                   start a Demo (or Live) bug-fixing session
* ``GET  /api/v3/sessions/{sid}``             fetch current session snapshot
* ``GET  /api/v3/sessions/{sid}/stream``      Server-Sent Events stream of live action trace
* ``POST /api/v3/sessions/{sid}/respond``     answer ASK or confirm/reject SUGGEST in place
* ``POST /api/v3/demo/compare``               compare DQN, rule_based, and search_test_verify on one case
* ``GET  /api/v3/benchmarks/gate3``           committed real Qwen-7B Gate 3 summary JSON (provenance-labelled)
* ``GET  /api/v3/benchmarks/gate4``           real Qwen-7B Gate 4 (balanced val selection) summary JSON
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from repoguard_v2.bugfix.service import BugFixService


class CreateSessionRequest(BaseModel):
    mode: Literal["demo", "live"] = "demo"
    case_id: str | None = None
    bug_report: str | None = Field(default=None, max_length=4000)
    policy: Literal["dqn", "rule_based", "search_test_verify"] = "dqn"
    risk: str | float = "balanced"
    interactive: bool = True
    use_safety_gate: bool = True


class RespondRequest(BaseModel):
    answer: str | None = Field(default=None, max_length=2000)
    confirmed_symbol: str | None = Field(default=None, max_length=300)
    reject_suggestion: bool = False


class CompareRequest(BaseModel):
    case_id: str
    risk: str | float = "balanced"
    use_safety_gate: bool = True


@lru_cache(maxsize=1)
def default_service() -> BugFixService:
    return BugFixService()


def build_v3_router(service: BugFixService | None = None) -> APIRouter:
    svc = service or default_service()
    router = APIRouter(prefix="/api/v3", tags=["repoguard-v3"])

    @router.get("/health")
    def health():
        return svc.health()

    @router.get("/demo/cases")
    def demo_cases(split: str = "test"):
        if split not in ("train", "validation", "test", "all"):
            raise HTTPException(422, "split must be train, validation, test, or all.")
        return {"mode": "demo", "cases": svc.list_demo_cases(split=split)}

    @router.post("/sessions", status_code=201)
    def create_session(body: CreateSessionRequest):
        if body.mode == "live":
            # Honest refusal rather than silently falling back to a fake LLM
            raise HTTPException(
                503,
                "Live GPU LLM mode is not attached to this CPU server. Use mode='demo' to replay real recorded Qwen2.5-Coder-7B-Instruct outcomes on held-out projects.",
            )
        if not body.case_id:
            raise HTTPException(422, "case_id is required when mode='demo'.")
        try:
            sess = svc.start_demo_session(
                case_id=body.case_id,
                policy_name=body.policy,
                risk=body.risk,
                interactive=body.interactive,
                use_safety_gate=body.use_safety_gate,
            )
            return sess.snapshot()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc

    @router.get("/sessions/{sid}")
    def get_session(sid: str):
        try:
            return svc.get_session(sid).snapshot()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.get("/sessions/{sid}/stream")
    def stream_session(sid: str):
        try:
            sess = svc.get_session(sid)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

        def event_gen():
            snap = sess.snapshot()
            yield f"event: status\ndata: {json.dumps({'status': snap['status'], 'mode': snap['mode'], 'risk': snap['risk'], 'risk_lambda': snap['risk_lambda']})}\n\n"
            for ev in snap["events"]:
                yield f"event: action\ndata: {json.dumps(ev)}\n\n"
            if snap["pending_prompt"] is not None:
                yield f"event: prompt\ndata: {json.dumps(snap['pending_prompt'])}\n\n"
            if snap["result"] is not None:
                yield f"event: result\ndata: {json.dumps(snap['result'])}\n\n"
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/sessions/{sid}/respond")
    def respond(sid: str, body: RespondRequest):
        try:
            sess = svc.respond_to_session(
                sid,
                answer=body.answer,
                confirmed_symbol=body.confirmed_symbol,
                reject_suggestion=body.reject_suggestion,
            )
            return sess.snapshot()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/demo/compare")
    def compare_policies(body: CompareRequest):
        rows = []
        for pol in ("dqn", "rule_based", "search_test_verify"):
            try:
                sess = svc.start_demo_session(
                    case_id=body.case_id,
                    policy_name=pol,
                    risk=body.risk,
                    interactive=False,
                    use_safety_gate=body.use_safety_gate,
                )
                snap = sess.snapshot()
                rows.append({
                    "policy": pol,
                    "status": snap["status"],
                    "events": snap["events"],
                    "result": snap["result"],
                })
            except RuntimeError as exc:
                rows.append({"policy": pol, "status": "unavailable", "error": str(exc)})
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        return {"mode": "demo", "case_id": body.case_id, "risk": body.risk, "policies": rows}

    @router.get("/benchmarks/gate3")
    def gate3_benchmarks():
        base = Path(__file__).resolve().parents[3] / "outputs" / "bugfix_gate3_exact"
        main_path = base / "gate3_exact_qwen7b_report.json"
        if not main_path.is_file():
            raise HTTPException(404, "Exact Gate 3 benchmark report not found.")
        out: dict[str, object] = {
            "main": json.loads(main_path.read_text(encoding="utf-8")),
        }
        supp_path = base / "gate3_exact_rule_gated_supp.json"
        if supp_path.is_file():
            out["rule_gated_supp"] = json.loads(supp_path.read_text(encoding="utf-8"))
        return out

    @router.get("/benchmarks/gate4")
    def gate4_benchmarks():
        base = Path(__file__).resolve().parents[3] / "outputs" / "bugfix_gate4_450_balanced"
        report_path = base / "gate4_450_qwen7b_report.json"
        if not report_path.is_file():
            raise HTTPException(404, "Gate 4 balanced benchmark report not found.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    return router

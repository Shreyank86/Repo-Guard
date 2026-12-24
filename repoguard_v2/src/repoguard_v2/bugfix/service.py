"""Unified backend service for RepoGuard v3 (bug-fixing + legacy Q&A 'review and explain').

Supports two clearly labelled modes:
* ``demo`` — replays REAL recorded Qwen2.5-Coder-7B-Instruct (``bugfix-v2``) outcomes on the
  held-out unseen test projects (``requests``, ``python-tabulate``). Works 100% offline on CPU!
* ``live`` — runs the configured generator on a real repository directory (honestly reports
  when no live GPU/API generator is configured instead of silently faking a real LLM).

Interactive ``ASK`` and ``SUGGEST`` ("did you mean"):
* When the controller picks ``ASK``, the session pauses in ``state="asking"`` with a clear
  question and waits for ``respond_to_session(session_id, answer=...)``.
* When the controller picks ``SUGGEST``, the session pauses in ``state="suggesting"`` with
  at most 3 candidates (name, file, line, summary) and NEVER applies a suggestion until the
  developer explicitly confirms or rejects it via ``respond_to_session(...)``.

Every decision trace emits plain-language step events suitable for SSE streaming, plus
a separate structured ``how_it_decided`` section with actions, risk dial, and reward metadata
(runtime-only; never exposes hidden grading tests in live mode, and labels demo truth clearly!).
"""

from __future__ import annotations

import difflib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from repoguard_v2.bugfix.controller_baselines import (
    BugFixPolicy,
    make_bugfix_rule_based,
    search_test_verify,
    with_verify_safety_gate,
)
from repoguard_v2.bugfix.env import (
    ABSTAIN,
    ANSWER_FIX,
    ASK,
    BUGFIX_ACTIONS,
    DEFAULT_BUGFIX_CFG,
    INSPECT,
    RUN_TEST,
    SEARCH,
    SUGGEST,
    VERIFY_FIX,
    BugFixEnv,
)
from repoguard_v2.bugfix.io import load_cases
from repoguard_v2.bugfix.llm import CachedBugFixGenerator, build_bugfix_messages
from repoguard_v2.bugfix.outcomes import BugFixOutcomeTable, load_outcome_tables
from repoguard_v2.bugfix.sandbox import sandbox_capabilities
from repoguard_v2.bugfix.types import BugCase, FixProposal
from repoguard_v2.config import PROJECT_ROOT
from repoguard_v2.controller.dqn import DQNAgent

RISK_PROFILES: dict[str, dict[str, Any]] = {
    "quick": {
        "key": "quick",
        "label": "Quick",
        "lambda": 0.5,
        "description": "Accepts slightly more uncertainty to move fast and keep coverage high.",
    },
    "balanced": {
        "key": "balanced",
        "label": "Balanced",
        "lambda": 1.0,
        "description": "Recommended default: balances fixing bugs against avoiding wrong patches.",
    },
    "strict": {
        "key": "strict",
        "label": "Strict",
        "lambda": 4.0,
        "description": "Strongly penalises wrong fixes; refuses unless checks pass clearly.",
    },
}

ACTION_PLAIN_LABELS: dict[str, str] = {
    "SEARCH": "Searching the repository for relevant code",
    "INSPECT": "Reading related functions and call context",
    "RUN_TEST": "Running the failing test in the sandbox",
    "ASK": "Asking for a missing detail",
    "SUGGEST": "Checking similar function names ('did you mean')",
    "VERIFY_FIX": "Generating a fix draft and verifying it with tests",
    "ANSWER_FIX": "Proposing the verified fix",
    "ABSTAIN": "Stopping honestly — not enough certainty to propose a safe fix",
}


def resolve_risk(risk: str | float | None) -> tuple[str, float]:
    """Normalize 'quick'/'balanced'/'strict' or numeric lambda into (profile_key, lambda)."""
    if risk is None:
        return "balanced", 1.0
    if isinstance(risk, str):
        key = risk.strip().lower()
        if key in RISK_PROFILES:
            return key, float(RISK_PROFILES[key]["lambda"])
        try:
            val = float(key)
        except ValueError as exc:
            raise ValueError(f"Unknown risk setting '{risk}'. Use quick, balanced, strict, or 0.25..4.0.") from exc
    else:
        val = float(risk)
    if not (0.25 <= val <= 4.0):
        raise ValueError(f"Risk lambda must be between 0.25 and 4.0 (got {val}).")
    closest = min(RISK_PROFILES.values(), key=lambda p: abs(np.log(p["lambda"]) - np.log(val)))
    return closest["key"], val


def _make_unified_diff(orig: str, new: str, filename: str) -> str:
    return "".join(
        difflib.unified_diff(
            orig.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )


@dataclass
class TraceEvent:
    step: int
    action: str
    title: str
    detail: str
    timestamp: float = field(default_factory=time.time)
    evidence_summary: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "action": self.action,
            "title": self.title,
            "detail": self.detail,
            "timestamp": round(self.timestamp, 3),
            "evidence_summary": self.evidence_summary,
        }


@dataclass
class BugFixSession:
    session_id: str
    mode: str  # "demo" | "live"
    policy_name: str
    risk_key: str
    risk_lambda: float
    case: BugCase
    table: BugFixOutcomeTable
    env: BugFixEnv
    policy: BugFixPolicy
    status: str = "loading"  # "loading" | "asking" | "suggesting" | "answered" | "abstained" | "failed"
    events: list[TraceEvent] = field(default_factory=list)
    pending_prompt: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    _awaiting_action: int | None = None  # ASK | SUGGEST when paused

    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "policy": self.policy_name,
            "risk": self.risk_key,
            "risk_lambda": self.risk_lambda,
            "status": self.status,
            "case": self.case.runtime_view(),
            "events": [e.to_json() for e in self.events],
            "pending_prompt": self.pending_prompt,
            "result": self.result,
            "created_at": round(self.created_at, 3),
            "updated_at": round(self.updated_at, 3),
        }


class BugFixService:
    """Thread-safe controller runtime backing the FastAPI v3 endpoints."""

    def __init__(
        self,
        data_dir: Path | None = None,
        demo_dir: Path | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        self.data_dir = data_dir or (PROJECT_ROOT / "data" / "bugfix_v3")
        self.demo_dir = demo_dir or (PROJECT_ROOT / "outputs" / "demo")
        self.cfg = cfg or DEFAULT_BUGFIX_CFG
        self._lock = threading.Lock()
        self._sessions: dict[str, BugFixSession] = {}
        self._cases: dict[str, BugCase] = {}
        self._tables: dict[str, BugFixOutcomeTable] = {}
        self._gen_cache: dict[tuple[str, int], FixProposal] = {}
        self._dqn_agent: DQNAgent | None = None
        self._dqn_meta: dict[str, Any] | None = None
        self._load_demo_assets()

    def _load_demo_assets(self) -> None:
        cases_path = self.data_dir / "dataset" / "cases.jsonl"
        outcomes_path = self.data_dir / "real_outcomes_exact_bugfix-v2_qwen7b.jsonl"
        self._replay_exact = outcomes_path.is_file()
        if not self._replay_exact:
            outcomes_path = self.data_dir / "real_outcomes_bugfix-v2_qwen7b.jsonl"
        gen_path = self.data_dir / "gen_exact_bugfix-v2_qwen7b.jsonl"
        if not gen_path.is_file():
            gen_path = self.data_dir / "gen_step4_bugfix-v2_qwen7b.jsonl"
        if cases_path.is_file():
            for c in load_cases(cases_path):
                # Keep first occurrence on rare duplicate hash (consistent with Gate 3 dedup)
                self._cases.setdefault(c.case_id, c)
        if outcomes_path.is_file():
            for t in load_outcome_tables(outcomes_path):
                self._tables.setdefault(t.case_id, t)
        if gen_path.is_file():
            for line in gen_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = rec["case_id"]
                lvl = rec.get("slot_key") if "slot_key" in rec else int(rec["level"])
                self._gen_cache.setdefault((cid, lvl), FixProposal.from_json(rec["proposal"]))

        ckpt_path = self.demo_dir / "bugfix_dqn.pt"
        meta_path = self.demo_dir / "bugfix_dqn.json"
        if ckpt_path.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            agent = DQNAgent(BugFixEnv.obs_dim, BugFixEnv.n_actions, meta.get("cfg", self.cfg))
            agent.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            self._dqn_agent = agent
            self._dqn_meta = meta

    def health(self) -> dict[str, Any]:
        held_out = [c for c in self._cases.values() if c.split == "test" and c.case_id in self._tables]
        return {
            "status": "ok",
            "mode_availability": {
                "demo": bool(held_out),
                "live": False,  # honest: no GPU LLM attached to local CPU API process
            },
            "demo_cases_count": len(held_out),
            "total_cached_cases": len(self._tables),
            "replay_mode": "exact" if getattr(self, "_replay_exact", False) else "legacy_incomplete",
            "dqn_checkpoint_loaded": self._dqn_agent is not None,
            "dqn_meta": {
                k: v for k, v in (self._dqn_meta or {}).items() if k != "cfg"
            } if self._dqn_meta else None,
            "sandbox": sandbox_capabilities(),
            "risk_profiles": list(RISK_PROFILES.values()),
        }

    def list_demo_cases(self, split: str = "test") -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cid, c in sorted(self._cases.items()):
            t = self._tables.get(cid)
            if t is None:
                continue
            if split != "all" and c.split != split:
                continue
            out.append({
                "case_id": c.case_id,
                "repo": c.repo,
                "split": c.split,
                "report_style": c.report_style,
                "bug_report": c.bug_report,
                "visible_test": c.visible_test,
                "has_suggest_candidates": t.suggest_found_match,
                "mode": "demo",
                "model": t.metadata.get("model_id", "unknown"),
                "revision": t.metadata.get("revision", "unknown"),
            })
        return out

    def _build_policy(self, policy_name: str, use_safety_gate: bool) -> BugFixPolicy:
        if policy_name == "dqn":
            if self._dqn_agent is None:
                raise RuntimeError("Trained bugfix DQN checkpoint is not loaded yet.")
            agent = self._dqn_agent
            base: BugFixPolicy = lambda obs, mask, _env: agent.act(obs, mask, greedy=True)
            return with_verify_safety_gate(base, strict_min_lambda=1.0) if use_safety_gate else base
        if policy_name == "rule_based":
            base = make_bugfix_rule_based(self.cfg)
            return with_verify_safety_gate(base, strict_min_lambda=1.0) if use_safety_gate else base
        if policy_name == "search_test_verify":
            return search_test_verify
        raise ValueError(f"Unknown policy '{policy_name}'. Use dqn, rule_based, or search_test_verify.")

    def _proposal_for_slot(self, case_id: str, slot_key: str) -> FixProposal | None:
        """Return ONLY the exact proposal generated for ``slot_key`` — never a richer fallback."""
        exact = self._gen_cache.get((case_id, slot_key))
        if exact is not None:
            return exact
        # Support reading legacy integer-level cache only if exact slot matches its exact legacy definition
        legacy_exact_map = {
            "c=none|i=0|t=0|a=0": 0,
            "c=search|i=0|t=0|a=0": 1,
            "c=search|i=0|t=1|a=0": 2,
            "c=search|i=1|t=1|a=1": 3,
            "c=suggest|i=0|t=0|a=0": 4,
            "c=suggest|i=0|t=1|a=0": 5,
        }
        lvl = legacy_exact_map.get(slot_key)
        if lvl is not None:
            return self._gen_cache.get((case_id, lvl))
        return None

    def start_demo_session(
        self,
        case_id: str,
        policy_name: str = "dqn",
        risk: str | float = "balanced",
        interactive: bool = True,
        use_safety_gate: bool = True,
    ) -> BugFixSession:
        if case_id not in self._cases or case_id not in self._tables:
            raise KeyError(f"Unknown demo case '{case_id}'.")
        risk_key, lam = resolve_risk(risk)
        case = self._cases[case_id]
        table = self._tables[case_id]
        pol = self._build_policy(policy_name, use_safety_gate=use_safety_gate)
        env = BugFixEnv([table], self.cfg, seed=0)
        env.reset(table, lam)

        sess = BugFixSession(
            session_id=str(uuid4()),
            mode="demo",
            policy_name=policy_name,
            risk_key=risk_key,
            risk_lambda=lam,
            case=case,
            table=table,
            env=env,
            policy=pol,
        )
        with self._lock:
            self._sessions[sess.session_id] = sess
        self._advance(sess, interactive=interactive)
        return sess

    def get_session(self, session_id: str) -> BugFixSession:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Unknown session '{session_id}'.")
            return self._sessions[session_id]

    def respond_to_session(
        self,
        session_id: str,
        *,
        answer: str | None = None,
        confirmed_symbol: str | None = None,
        reject_suggestion: bool = False,
    ) -> BugFixSession:
        sess = self.get_session(session_id)
        if sess.status not in ("asking", "suggesting") or sess._awaiting_action is None:
            raise ValueError(f"Session is not awaiting input (status={sess.status}).")

        pending_action = sess._awaiting_action
        sess._awaiting_action = None
        sess.pending_prompt = None
        sess.updated_at = time.time()

        if pending_action == ASK:
            user_txt = (answer or "").strip() or sess.case.user_answer
            _, _, done, _ = sess.env.step(ASK)
            sess.events.append(
                TraceEvent(
                    step=len(sess.events) + 1,
                    action="ASK",
                    title="Developer replied to follow-up question",
                    detail=user_txt or "No extra detail provided.",
                    evidence_summary={"ask_gave_new_info": bool(user_txt)},
                )
            )
            if done:
                self._finalize(sess, sess.env.record.actions[-1])  # type: ignore[union-attr]
                return sess
        elif pending_action == SUGGEST:
            # Never act on a suggestion unless explicitly confirmed!
            confirmed = bool(confirmed_symbol) and not reject_suggestion
            _, _, done, _ = sess.env.step(SUGGEST)
            if not confirmed:
                # Override env confirmation flag cleanly when user explicitly rejected
                sess.env._suggest_confirmed = False
                sess.env.st.dialog_feats["suggest_confirmed"] = 0.0  # type: ignore[union-attr]
                sess.env.st.retrieval_feats = dict(sess.table.search_feats)  # type: ignore[union-attr]
                detail = "User rejected suggestions — continuing without assuming any candidate."
            else:
                detail = f"User confirmed `{confirmed_symbol}`."
            sess.events.append(
                TraceEvent(
                    step=len(sess.events) + 1,
                    action="SUGGEST",
                    title="Did-you-mean confirmation received",
                    detail=detail,
                    evidence_summary={"confirmed": confirmed, "symbol": confirmed_symbol or ""},
                )
            )
            if done:
                self._finalize(sess, sess.env.record.actions[-1])  # type: ignore[union-attr]
                return sess

        self._advance(sess, interactive=True)
        return sess

    def _advance(self, sess: BugFixSession, interactive: bool) -> None:
        while True:
            obs = sess.env.obs()
            mask = sess.env.valid_mask()
            action = int(sess.policy(obs, mask, sess.env))
            aname = BUGFIX_ACTIONS[action]

            # Interactive pause points for ASK and SUGGEST (when suggestions exist)
            if interactive and action == ASK:
                sess.status = "asking"
                sess._awaiting_action = ASK
                sess.pending_prompt = {
                    "kind": "ask",
                    "question": (
                        "I need a bit more detail to narrow this down. "
                        "Can you share the failing test name, error message, or input that triggers the bug?"
                    ),
                    "demo_hint": sess.case.user_answer,
                }
                sess.events.append(
                    TraceEvent(
                        step=len(sess.events) + 1,
                        action="ASK",
                        title=ACTION_PLAIN_LABELS["ASK"],
                        detail="Waiting for developer clarification before proposing a patch.",
                    )
                )
                sess.updated_at = time.time()
                return

            if interactive and action == SUGGEST:
                cands = sess.table.suggest_candidates[:3]
                if cands:
                    sess.status = "suggesting"
                    sess._awaiting_action = SUGGEST
                    sess.pending_prompt = {
                        "kind": "suggest",
                        "message": "The referenced name was not found exactly. Did you mean one of these? Please confirm before I continue.",
                        "candidates": cands,
                        "requires_confirmation": True,
                    }
                    sess.events.append(
                        TraceEvent(
                            step=len(sess.events) + 1,
                            action="SUGGEST",
                            title=ACTION_PLAIN_LABELS["SUGGEST"],
                            detail=f"Found {len(cands)} candidate(s); waiting for user confirmation.",
                            evidence_summary={"candidates": len(cands)},
                        )
                    )
                    sess.updated_at = time.time()
                    return

            # Execute non-interactive step
            _, _, done, _ = sess.env.step(action)
            step_no = len(sess.events) + 1
            detail, ev_sum = self._describe_step(sess, action)
            sess.events.append(
                TraceEvent(
                    step=step_no,
                    action=aname,
                    title=ACTION_PLAIN_LABELS[aname],
                    detail=detail,
                    evidence_summary=ev_sum,
                )
            )
            sess.updated_at = time.time()
            if done:
                self._finalize(sess, aname)
                return

    def _describe_step(self, sess: BugFixSession, action: int) -> tuple[str, dict[str, Any]]:
        st = sess.env.st
        assert st is not None
        if action == SEARCH:
            top1 = round(st.retrieval_feats.get("retr_top1", 0.0), 3)
            has_sym = bool(st.retrieval_feats.get("evidence_has_symbol", 0.0) >= 0.5)
            return f"Retrieved code candidates (top relevance score {top1}, exact symbol match={has_sym}).", {"retr_top1": top1, "has_symbol": has_sym}
        if action == INSPECT:
            cnt = round(st.retrieval_feats.get("evidence_count_norm", 0.0) * 8)
            return f"Expanded surrounding callers, callees, and class context ({cnt} chunks).", {"chunks": cnt}
        if action == RUN_TEST:
            is_assert = bool(st.test_feats.get("test_is_assertion", 0.0) >= 0.5)
            is_rt = bool(st.test_feats.get("test_is_runtime_err", 0.0) >= 0.5)
            return f"Ran `{sess.case.visible_test}` in sandbox (assertion_err={is_assert}, runtime_err={is_rt}).", {"assertion": is_assert, "runtime_err": is_rt}
        if action == ASK:
            return f"Developer clarified: {sess.case.user_answer or 'no additional detail.'}", {"ask_gave_new_info": bool(sess.case.user_answer)}
        if action == SUGGEST:
            if sess.table.suggest_candidates:
                top = sess.table.suggest_candidates[0]["qualname"]
                return f"Confirmed similar symbol `{top}`.", {"top_candidate": top}
            return "No repository symbol matched above the similarity threshold.", {"top_candidate": ""}
        if action == VERIFY_FIX:
            vf = st.verify_feats
            verdict = "pass" if vf.get("verify_pass") else ("fail" if vf.get("verify_fail") else "inconclusive")
            if vf.get("draft_abstained"):
                detail = "Model responded `insufficient_evidence` (no patch proposed)."
            elif vf.get("draft_malformed"):
                detail = "Model output failed strict format parsing (treated as failure)."
            elif not vf.get("patch_applied"):
                detail = "Patch could not be applied cleanly to the target function."
            else:
                detail = f"Sandbox visible test + suite verdict: **{verdict}**."
            return detail, {"verdict": verdict, "patch_applied": bool(vf.get("patch_applied"))}
        if action == ANSWER_FIX:
            return "Submitting proposed fix with verification evidence.", {}
        return "Refusing to propose an unreliable patch.", {}

    def _finalize(self, sess: BugFixSession, final_action: str) -> None:
        rec = sess.env.record
        assert rec is not None
        slot = sess.env._current_slot() if final_action == "ANSWER_FIX" else None
        prop = self._proposal_for_slot(sess.case.case_id, slot.slot_key) if slot else None
        diff = ""
        if prop and prop.status == "fix" and prop.replacement_code.strip():
            diff = _make_unified_diff(sess.case.mutated_func_code, prop.replacement_code, prop.file or sess.case.file)

        if final_action == "ABSTAIN":
            sess.status = "abstained"
        elif slot and slot.visible_verdict == "inconclusive" and (slot.draft_malformed or not slot.patch_applied):
            sess.status = "failed"
        else:
            sess.status = "answered"

        unverified_items = [
            "Hidden grading tests are never shown to the runtime verifier or developer.",
            "Static/dynamic side effects outside the repository test file are not tested.",
        ]
        if not sess.env.st.did_verify_fix:  # type: ignore[union-attr]
            unverified_items.insert(0, "Patch was NOT run through the sandbox verifier before replying.")

        # Honest provenance & decision metadata (separate 'how_it_decided' payload)
        sess.result = {
            "status": sess.status,
            "mode": sess.mode,
            "demo_label": "Recorded Qwen2.5-Coder-7B-Instruct (bugfix-v2) outcome on held-out project" if sess.mode == "demo" else None,
            "model": sess.table.metadata.get("model_id", "unknown"),
            "revision": sess.table.metadata.get("revision", "unknown"),
            "prompt_version": sess.table.metadata.get("prompt_version", "unknown"),
            "cause": prop.cause if (prop and final_action == "ANSWER_FIX") else "Not enough verified certainty to propose a safe fix.",
            "location": {
                "file": prop.file if (prop and prop.file) else sess.case.file,
                "function": prop.function if (prop and prop.function) else sess.case.symbol,
            } if final_action == "ANSWER_FIX" else None,
            "diff": diff if final_action == "ANSWER_FIX" else "",
            "replacement_code": prop.replacement_code if (prop and final_action == "ANSWER_FIX") else "",
            "verification": {
                "verdict": rec.visible_verdict,
                "patch_applied": bool(slot.patch_applied) if slot else False,
                "did_run_test": bool(sess.env.st.did_run_test),  # type: ignore[union-attr]
                "did_verify_fix": bool(sess.env.st.did_verify_fix),  # type: ignore[union-attr]
                "reason": slot.reason if slot else "Abstained before submitting a patch.",
            },
            # Never fabricate a calibrated probability we didn't produce!
            "confidence_basis": (
                f"Risk setting: {sess.risk_key} (λ={sess.risk_lambda}); "
                f"visible verifier verdict: {rec.visible_verdict}. "
                "No uncalibrated percentage score is shown."
            ),
            "unverified": unverified_items,
            "how_it_decided": {
                "policy": sess.policy_name,
                "risk": sess.risk_key,
                "risk_lambda": sess.risk_lambda,
                "actions": list(rec.actions),
                "step_cost": round(rec.step_cost, 4),
                "tokens_used": rec.tokens,
                "final_slot": rec.final_slot,
                # Demo-only offline evaluation label (explicitly flagged, never used at runtime!)
                "demo_eval_only": {
                    "graded_outcome": rec.outcome,
                    "reward": round(rec.reward, 4),
                    "unsolvable": sess.table.unsolvable,
                } if sess.mode == "demo" else None,
            },
        }
        sess.updated_at = time.time()

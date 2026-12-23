"""Repo-agnostic, runtime-only state features for the bug-fixing controller.

Design goals:
* STRICT NO-LEAKAGE: never uses case_id, repo name, file path, symbol name, mutation_type,
  report_style, hidden_tests, original_func_code, or unsolvable labels.
* GENERALISATION FIRST: every feature is a normalised ratio, score, or boolean flag in [0, 1]
  so a small controller trained on a few train projects generalises cleanly to unseen
  validation/test projects and never memorises particular test cases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# name: (group, available_after, meaning)
BUGFIX_FEATURE_SPEC: dict[str, tuple[str, str, str]] = {
    # Report-level signals (step 0, text + index only — no oracle truth)
    "has_named_symbol": ("report", "step0", "1 if bug report names a code identifier"),
    "symbol_resolved": ("report", "step0", "share of named identifiers found in symbol table"),
    "symbol_ambiguous": ("report", "step0", "1 if a named symbol exists in 2+ files"),
    "near_miss_score": ("report", "step0", "best did-you-mean combined score for unresolved symbol"),
    "has_named_file": ("report", "step0", "1 if report names a file path"),
    "named_file_exists": ("report", "step0", "1 if named file exists in repo index"),
    "has_traceback_cue": ("report", "step0", "1 if report already contains an error/exception cue"),
    "has_test_name_cue": ("report", "step0", "1 if report mentions a test name"),
    "report_length_norm": ("report", "step0", "min(words, 60) / 60 — proxy for specificity"),
    # Retrieval signals (after SEARCH / INSPECT / SUGGEST confirm)
    "retr_top1": ("retrieval", "search", "normalised fused score of top retrieved chunk"),
    "retr_margin": ("retrieval", "search", "top1 - top2 fused score"),
    "method_agreement": ("retrieval", "search", "share of retrieval methods voting for top chunk"),
    "evidence_has_symbol": ("retrieval", "search", "1 if retrieved chunks define a resolved/confirmed symbol"),
    "evidence_count_norm": ("retrieval", "search", "min(chunks, 8) / 8"),
    # Test execution signals (after RUN_TEST)
    "test_has_traceback": ("test", "run_test", "1 if test run returned failure output"),
    "test_is_assertion": ("test", "run_test", "1 if failure output mentions AssertionError/assert"),
    "test_is_runtime_err": ("test", "run_test", "1 if failure output mentions Type/Value/Key/Index/UnboundLocal/Attribute error"),
    # Clarification / suggestion signals (after ASK / SUGGEST)
    "ask_gave_new_info": ("dialog", "ask", "1 if developer reply added non-empty detail"),
    "suggest_found_match": ("dialog", "suggest", "1 if did-you-mean returned >=1 candidate above threshold"),
    "suggest_confirmed": ("dialog", "suggest", "1 if developer confirmed a suggested candidate"),
    # Runtime patch verifier signals (after VERIFY_FIX on current evidence)
    "draft_abstained": ("verify", "verify_fix", "1 if model returned insufficient_evidence"),
    "draft_malformed": ("verify", "verify_fix", "1 if model output failed strict format parsing"),
    "patch_applied": ("verify", "verify_fix", "1 if replacement AST patch applied cleanly"),
    "verify_pass": ("verify", "verify_fix", "1 if visible failing test AND visible suite passed"),
    "verify_fail": ("verify", "verify_fix", "1 if visible test or regression suite failed"),
    "verify_inconclusive": ("verify", "verify_fix", "1 if patch/test run was inconclusive"),
    # Action history & budget
    "did_search": ("progress", "always", "1 if SEARCH ran"),
    "did_inspect": ("progress", "always", "1 if INSPECT ran"),
    "did_run_test": ("progress", "always", "1 if RUN_TEST ran"),
    "did_ask": ("progress", "always", "1 if ASK ran"),
    "did_suggest": ("progress", "always", "1 if SUGGEST ran"),
    "did_verify_fix": ("progress", "always", "1 if VERIFY_FIX ran for current evidence"),
    "step_fraction": ("progress", "always", "steps taken / max_steps"),
    "tokens_norm": ("resource", "always", "min(tokens_used, 6000) / 6000"),
    "risk_lambda": ("resource", "always", "normalised log(lambda) in [0, 1]"),
    # Mode indicator so the same controller architecture can serve bug-fixing and Q&A
    "mode_is_bugfix": ("mode", "always", "1 for bug-fixing mode, 0 for structural Q&A mode"),
}

BUGFIX_FEATURE_NAMES = list(BUGFIX_FEATURE_SPEC)
N_BUGFIX_FEATURES = len(BUGFIX_FEATURE_NAMES)


@dataclass
class BugFixState:
    report_feats: dict[str, float]
    retrieval_feats: dict[str, float] = field(default_factory=dict)
    test_feats: dict[str, float] = field(default_factory=dict)
    dialog_feats: dict[str, float] = field(default_factory=dict)
    verify_feats: dict[str, float] = field(default_factory=dict)
    did_search: bool = False
    did_inspect: bool = False
    did_run_test: bool = False
    did_ask: bool = False
    did_suggest: bool = False
    did_verify_fix: bool = False
    step: int = 0
    tokens: int = 0
    risk_lambda: float = 1.0
    mode_is_bugfix: bool = True


def _lambda_norm(lam: float, lmin: float, lmax: float) -> float:
    return float(np.clip(math.log(max(lam, 1e-6) / lmin) / math.log(lmax / lmin), 0.0, 1.0))


def report_features_from_text(
    bug_report: str,
    qa_symbols: list[str],
    qa_files: list[str],
    symbol_resolved_share: float,
    symbol_ambiguous: bool,
    near_miss_score: float,
    named_file_exists: bool,
) -> dict[str, float]:
    """Compute step-0 features strictly from the plain-language bug report and repo index."""
    low = bug_report.lower()
    words = len(bug_report.split())
    has_tb = any(
        k in low
        for k in (
            "traceback",
            "assertionerror",
            "assert ",
            "typeerror",
            "valueerror",
            "keyerror",
            "indexerror",
            "unboundlocalerror",
            "attributeerror",
            "failed ",
            "error:",
        )
    )
    has_test = "test_" in low or "::test" in low or "test " in low
    return {
        "has_named_symbol": float(bool(qa_symbols)),
        "symbol_resolved": float(np.clip(symbol_resolved_share, 0.0, 1.0)),
        "symbol_ambiguous": float(symbol_ambiguous),
        "near_miss_score": float(np.clip(near_miss_score, 0.0, 1.0)),
        "has_named_file": float(bool(qa_files)),
        "named_file_exists": float(bool(qa_files) and named_file_exists),
        "has_traceback_cue": float(has_tb),
        "has_test_name_cue": float(has_test),
        "report_length_norm": float(min(words, 60) / 60.0),
    }


def test_output_features(failing_output: str) -> dict[str, float]:
    if not failing_output or not failing_output.strip():
        return {"test_has_traceback": 0.0, "test_is_assertion": 0.0, "test_is_runtime_err": 0.0}
    low = failing_output.lower()
    is_assert = "assertionerror" in low or "e   assert " in low or "assert " in low
    is_rt = any(
        e in low
        for e in ("typeerror", "valueerror", "keyerror", "indexerror", "unboundlocalerror", "attributeerror", "zerodivisionerror")
    )
    return {
        "test_has_traceback": 1.0,
        "test_is_assertion": float(is_assert),
        "test_is_runtime_err": float(is_rt),
    }


def to_bugfix_vector(st: BugFixState, max_steps: int, lmin: float, lmax: float) -> np.ndarray:
    vals: dict[str, float] = {k: 0.0 for k in BUGFIX_FEATURE_NAMES}
    vals.update(st.report_feats)
    if st.did_search or st.did_suggest:
        vals.update(st.retrieval_feats)
    if st.did_run_test:
        vals.update(st.test_feats)
    vals.update(st.dialog_feats)
    if st.did_verify_fix:
        vals.update(st.verify_feats)
    vals.update({
        "did_search": float(st.did_search),
        "did_inspect": float(st.did_inspect),
        "did_run_test": float(st.did_run_test),
        "did_ask": float(st.did_ask),
        "did_suggest": float(st.did_suggest),
        "did_verify_fix": float(st.did_verify_fix),
        "step_fraction": float(min(1.0, st.step / max(1, max_steps))),
        "tokens_norm": float(min(1.0, st.tokens / 6000.0)),
        "risk_lambda": _lambda_norm(st.risk_lambda, lmin, lmax),
        "mode_is_bugfix": float(st.mode_is_bugfix),
    })
    vec = np.array([vals[k] for k in BUGFIX_FEATURE_NAMES], dtype=np.float32)
    assert vec.shape == (N_BUGFIX_FEATURES,) and np.all((vec >= 0.0) & (vec <= 1.0))
    return vec

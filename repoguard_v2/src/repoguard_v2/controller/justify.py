"""Per-input comparison (without vs. with RepoGuard) and decision justification."""

from __future__ import annotations

from typing import Any

from repoguard_v2.controller.env import EpisodeRecord
from repoguard_v2.controller.outcomes import LevelOutcome, OutcomeTable

BENCHMARK_CONTEXT = {
    "dataset": "Qwen2.5-Coder-3B-Instruct held-out test split (n = 90, λ = 1.0)",
    "without_model_hallucination": 0.6905,
    "dqn_seed0_hallucination": 0.1020,
    "dqn_5seed_hallucination": 0.0840,
    "rule_based_hallucination": 0.0,
    "without_model_accuracy": 0.1905,
    "dqn_seed0_accuracy": 0.7959,
    "dqn_5seed_accuracy": 0.7870,
    "rule_based_accuracy": 0.9070,
}


def summarize_level(lv: LevelOutcome) -> dict[str, Any]:
    """Summarize generator status and AST verification counts for one evidence level."""
    g = lv.graded
    n_claims = int(g.get("n_claims", 0))
    n_verified = int(g.get("n_verified", 0))
    n_refuted = int(g.get("n_refuted", 0))
    n_uncertain = int(g.get("n_partial", 0)) + int(g.get("n_unsupported", 0))
    if g.get("status") == "insufficient_evidence":
        status = "abstained"
    elif n_refuted > 0:
        status = "hallucination"
    elif n_claims > 0 and n_verified == n_claims:
        status = "verified"
    else:
        status = "unverified"
    return {
        "level": lv.level,
        "status": status,
        "answer": lv.answer,
        "claims_total": n_claims,
        "claims_verified": n_verified,
        "claims_refuted": n_refuted,
        "claims_uncertain": n_uncertain,
        "verified_ratio": round(float(lv.verification.get("verified_ratio", 0.0)), 4),
        "verdicts": list(lv.verdicts),
        "tokens": int(g.get("tokens", 0)),
    }


def _ast_precheck_reason(qf: dict[str, float]) -> str:
    if qf.get("runtime_cue", 0.0) >= 1.0:
        return "AST pre-check flagged a runtime-state cue; static repository code cannot observe live execution."
    if qf.get("has_named_symbol", 0.0) >= 1.0 and qf.get("symbol_resolved", 0.0) < 1.0:
        sim = qf.get("near_miss_similarity", 0.0)
        if sim >= 0.75:
            return (
                f"AST pre-check did not find the named symbol and detected a close near-miss "
                f"(similarity {sim:.0%}) — high typo/trap hallucination risk."
            )
        unres = qf.get("unresolved_identifier_share", 0.0)
        return (
            f"AST pre-check could not resolve all named symbols in the repository index "
            f"(unresolved share {unres:.0%})."
        )
    if qf.get("has_named_file", 0.0) >= 1.0 and qf.get("named_file_exists", 0.0) < 1.0:
        return "AST pre-check found that the file path named in the question does not exist in the repository."
    if (
        qf.get("has_named_file", 0.0) >= 1.0
        and qf.get("symbol_resolved", 0.0) >= 1.0
        and qf.get("symbol_in_named_file", 0.0) < 1.0
    ):
        return "AST pre-check found that the resolved symbol is not defined inside the file named in the question."
    if qf.get("symbol_ambiguous", 0.0) >= 1.0:
        return "AST pre-check found the named symbol defined in multiple files; evidence disambiguation is needed."
    if qf.get("has_named_symbol", 0.0) >= 1.0:
        return "AST pre-check resolved the named symbol cleanly in the repository symbol table."
    return "Question has no explicit code symbol identifier; relying on hybrid retrieval and AST claim checking."


def _retrieval_reason(table: OutcomeTable, actions: list[str]) -> str:
    if "SEARCH" not in actions:
        if actions and actions[-1] == "ABSTAIN":
            return "Skipped retrieval (SEARCH) and abstained at step 0 based on AST risk features, saving tokens."
        return "Answered directly at Level 0 without running repository retrieval (SEARCH)."
    lvl = 2 if "INSPECT" in actions else 1
    retr = table.levels[lvl].retrieval
    n_chunks = len(table.levels[lvl].evidence_ids)
    sym_note = "matched target symbol" if retr.get("evidence_has_symbol", 0.0) >= 1.0 else "no exact target symbol match"
    inspect_note = " + INSPECT structural expansion" if lvl == 2 else ""
    return (
        f"Hybrid retrieval (SEARCH{inspect_note}) fetched {n_chunks} passage(s): "
        f"top-1 score {retr.get('retr_top1', 0.0):.2f}, method agreement {retr.get('method_agreement', 0.0):.0%} ({sym_note})."
    )


def _policy_reason(
    table: OutcomeTable,
    rec: EpisodeRecord,
    with_summary: dict[str, Any],
    policy_label: str,
    risk: float,
) -> str:
    final_action = rec.actions[-1] if rec.actions else "ABSTAIN"
    if final_action == "ABSTAIN":
        check_lvl = 2 if "INSPECT" in rec.actions else (1 if "SEARCH" in rec.actions else 0)
        check_sum = summarize_level(table.levels[check_lvl])
        if "VERIFY" in rec.actions:
            return (
                f"{policy_label} ran VERIFY at L{check_lvl} ({check_sum['claims_verified']}/{check_sum['claims_total']} "
                f"verified, {check_sum['claims_refuted']} refuted, status: {check_sum['status']}) and selected ABSTAIN "
                f"at λ={risk:g} to avoid an ungrounded or hallucinated answer."
            )
        return (
            f"{policy_label} selected ABSTAIN at λ={risk:g} before answering "
            f"(candidate L{check_lvl} had status '{check_sum['status']}'), avoiding a potential -{risk:g} hallucination penalty."
        )
    if with_summary["status"] == "abstained":
        return (
            f"{policy_label} reached {final_action} at L{with_summary['level']} (λ={risk:g}), "
            "and the generator itself declined due to insufficient evidence."
        )
    verify_note = (
        "verified claims with VERIFY"
        if "VERIFY" in rec.actions
        else "did not select VERIFY (diagnostic check shown)"
    )
    return (
        f"{policy_label} selected {final_action} at L{with_summary['level']} (λ={risk:g}) and {verify_note}: "
        f"{with_summary['claims_verified']}/{with_summary['claims_total']} claims verified, "
        f"{with_summary['claims_refuted']} refuted."
    )


def build_comparison_and_justification(
    table: OutcomeTable,
    rec: EpisodeRecord,
    policy_label: str,
    risk: float,
) -> tuple[dict[str, Any], list[str]]:
    """Build a structured without-vs-with comparison and per-input justification."""
    without_summary = summarize_level(table.levels[0])
    final_action = rec.actions[-1] if rec.actions else "ABSTAIN"
    if final_action == "ABSTAIN" or rec.answered_level is None:
        with_summary: dict[str, Any] = {
            "level": None,
            "status": "abstained",
            "abstained": True,
            "answer": "Abstained — declined to answer without reliable repository support.",
            "claims_total": 0,
            "claims_verified": 0,
            "claims_refuted": 0,
            "claims_uncertain": 0,
            "verified_ratio": 0.0,
            "verdicts": [],
            "tokens": int(rec.tokens),
        }
    else:
        with_summary = summarize_level(table.levels[rec.answered_level])
        with_summary["abstained"] = with_summary["status"] == "abstained"
        with_summary["tokens"] = int(rec.tokens or with_summary["tokens"])

    l0_ref = without_summary["claims_refuted"]
    l0_ver = without_summary["claims_verified"]
    l0_tot = without_summary["claims_total"]
    w_ref = with_summary["claims_refuted"]
    w_ver = with_summary["claims_verified"]
    w_tot = with_summary["claims_total"]

    hallucination_avoided = (l0_ref > 0 or without_summary["status"] == "hallucination") and w_ref == 0
    refuted_reduced = max(0, l0_ref - w_ref)
    verified_gained = w_ver - l0_ver

    if hallucination_avoided:
        if with_summary["abstained"]:
            verdict_summary = (
                f"Prevented hallucination: without RepoGuard, direct generation produced {l0_ref} refuted claim(s); "
                f"{policy_label} detected missing ground-truth support and abstained safely."
            )
        else:
            verdict_summary = (
                f"Prevented hallucination: without RepoGuard, direct generation produced {l0_ref} refuted claim(s); "
                f"{policy_label} grounded the answer in repository evidence with 0 refuted claims "
                f"({w_ver}/{w_tot} verified)."
            )
    elif with_summary["status"] == "verified" and without_summary["status"] != "verified":
        verdict_summary = (
            f"Improved grounding: without RepoGuard, direct generation had {l0_ver}/{l0_tot} verified claims "
            f"({without_summary['status']}); {policy_label} verified {w_ver}/{w_tot} claims against the AST."
        )
    elif with_summary["abstained"] and without_summary["status"] == "unverified":
        verdict_summary = (
            f"Safe refusal: without RepoGuard, direct generation made an unverified guess "
            f"({l0_ver}/{l0_tot} verified); {policy_label} abstained instead of guessing."
        )
    elif with_summary["status"] == "verified" and without_summary["status"] == "verified":
        verdict_summary = (
            f"Confirmed with evidence: both direct generation and {policy_label} verified all claims "
            f"({w_ver}/{w_tot}), and {policy_label} attached traceable source citations."
        )
    elif with_summary["abstained"] and without_summary["status"] == "abstained":
        verdict_summary = "Both direct generation and RepoGuard abstained due to insufficient repository evidence."
    else:
        verdict_summary = (
            f"Without RepoGuard: {without_summary['status']} ({l0_ver}/{l0_tot} verified, {l0_ref} refuted). "
            f"With {policy_label}: {with_summary['status']} ({w_ver}/{w_tot} verified, {w_ref} refuted)."
        )

    justification = [
        _ast_precheck_reason(table.question_feats),
        _retrieval_reason(table, rec.actions),
        _policy_reason(table, rec, with_summary, policy_label, risk),
        verdict_summary,
    ]

    comparison = {
        "without_model": without_summary,
        "with_model": with_summary,
        "improvement": {
            "hallucination_avoided": hallucination_avoided,
            "refuted_reduced": refuted_reduced,
            "verified_gained": verified_gained,
            "verdict_summary": verdict_summary,
        },
        "benchmark": BENCHMARK_CONTEXT,
    }
    return comparison, justification

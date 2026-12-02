"""Shared evaluation outcome classification and trace-normalization helpers.

Aligns offline evaluation scripts (`run_pilot_20.py`, `evaluate_rl.py`,
`run_phase2_baselines.py`) with Phase 2 `GenerationOutcome` and Phase 3C
`SemanticOutcome` classifications without modifying RL rewards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from repoguard.agent.action_executor import GenerationOutcome, classify_generation_outcome
from repoguard.agent.environment import SemanticOutcome
from repoguard.schemas import RLAction
from repoguard.verification.models import ClaimVerdict, VerdictStatus


@dataclass(frozen=True)
class EvaluationOutcomeSummary:
    """Consistent evaluation-level classification for a single episode or prediction."""

    final_action: str | None
    generation_outcome: str | None
    semantic_outcome: str | None
    controller_abstained: bool
    llm_abstained: bool
    abstained: bool
    correctness_outcome: str
    hallucination_outcome: bool
    zero_expected_facts: bool
    insufficient_annotation: bool


def _as_str(val: str | GenerationOutcome | SemanticOutcome | RLAction | None) -> str | None:
    if val is None:
        return None
    return str(val.value) if hasattr(val, "value") else str(val)


def classify_evaluation_outcome(
    *,
    final_action: str | RLAction | None,
    answer_text: str | None,
    answerable: bool,
    verdict: str | None = None,
    claims: Sequence[ClaimVerdict] | None = None,
    matched_facts: int | None = None,
    required_facts: int | None = None,
    generation_outcome: str | GenerationOutcome | None = None,
    semantic_outcome: str | SemanticOutcome | None = None,
    zero_expected_facts: bool | None = None,
    insufficient_annotation: bool | None = None,
) -> EvaluationOutcomeSummary:
    """Classify an episode or baseline prediction into aligned abstention and outcome fields."""
    action_str_raw = _as_str(final_action)
    action_str = action_str_raw.lower() if action_str_raw is not None else None
    controller_abstained = action_str == RLAction.ABSTAIN.value

    if controller_abstained:
        resolved_gen_outcome: str | None = None
    elif generation_outcome is not None:
        resolved_gen_outcome = _as_str(generation_outcome)
    else:
        resolved_gen_outcome = classify_generation_outcome(answer_text).value

    llm_abstained = (
        not controller_abstained
        and resolved_gen_outcome == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
    )
    # Count overall abstention at most once even if both flags were ever True.
    abstained = bool(controller_abstained or llm_abstained)

    provided_sem = _as_str(semantic_outcome)
    has_refuted = (
        any(c.status == VerdictStatus.REFUTED for c in claims)
        if claims is not None
        else (verdict == "refuted")
    )
    all_verified = (
        (bool(claims) and all(c.status == VerdictStatus.VERIFIED for c in claims))
        if claims is not None
        else (verdict == "verified")
    )
    all_unverifiable = (
        bool(claims) and all(c.status == VerdictStatus.UNVERIFIABLE for c in claims)
        if claims is not None
        else False
    )
    claim_count = len(claims) if claims is not None else None

    is_answer_action = action_str is None or action_str in (
        RLAction.ANSWER.value,
        RLAction.ANSWER_WITH_EVIDENCE.value,
    )
    zero_facts_flag = bool(
        zero_expected_facts
        if zero_expected_facts is not None
        else (
            is_answer_action
            and not abstained
            and answerable
            and required_facts == 0
            and resolved_gen_outcome == GenerationOutcome.SUBSTANTIVE_ANSWER.value
            and (claim_count is None or claim_count > 0)
            and not has_refuted
        )
    )
    insuff_flag = bool(
        insufficient_annotation if insufficient_annotation is not None else zero_facts_flag
    )

    if controller_abstained:
        correctness_outcome = (
            "controller_abstained_unanswerable"
            if not answerable
            else "controller_abstained_answerable"
        )
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.CONTROLLER_ABSTAIN.value
    elif llm_abstained:
        correctness_outcome = (
            "llm_abstained_unanswerable" if not answerable else "llm_abstained_answerable"
        )
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.EXPLICIT_LLM_ABSTAIN.value
    elif not is_answer_action:
        correctness_outcome = "incomplete"
        hallucination_outcome = False
        resolved_sem = provided_sem
    elif resolved_gen_outcome == GenerationOutcome.EMPTY_OR_MALFORMED.value:
        correctness_outcome = "malformed_generation"
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.MALFORMED_GENERATION.value
    elif claim_count == 0:
        correctness_outcome = "claim_extraction_failure"
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.CLAIM_EXTRACTION_FAILURE.value
    elif has_refuted:
        correctness_outcome = "refuted"
        hallucination_outcome = True
        resolved_sem = provided_sem or SemanticOutcome.REFUTED_ANSWER.value
    elif not answerable:
        correctness_outcome = "unanswerable_answered"
        hallucination_outcome = True
        resolved_sem = provided_sem or SemanticOutcome.UNSUPPORTED_ANSWER.value
    elif required_facts == 0:
        correctness_outcome = "inconclusive_verification"
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.INCONCLUSIVE_VERIFICATION.value
    elif required_facts and matched_facts == required_facts and all_verified:
        correctness_outcome = "full"
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.CORRECT_ANSWER.value
    elif matched_facts and matched_facts > 0:
        correctness_outcome = "partial"
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.PARTIALLY_SUPPORTED_ANSWER.value
    elif all_unverifiable:
        correctness_outcome = "inconclusive_verification"
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.INCONCLUSIVE_VERIFICATION.value
    elif claims is None and verdict == "unsupported":
        correctness_outcome = "unknown"
        hallucination_outcome = False
        resolved_sem = provided_sem or "unknown"
    else:
        correctness_outcome = "unsupported"
        hallucination_outcome = False
        resolved_sem = provided_sem or SemanticOutcome.UNSUPPORTED_ANSWER.value

    return EvaluationOutcomeSummary(
        final_action=action_str_raw,
        generation_outcome=resolved_gen_outcome,
        semantic_outcome=resolved_sem,
        controller_abstained=controller_abstained,
        llm_abstained=llm_abstained,
        abstained=abstained,
        correctness_outcome=correctness_outcome,
        hallucination_outcome=hallucination_outcome,
        zero_expected_facts=zero_facts_flag,
        insufficient_annotation=insuff_flag,
    )


def normalize_historical_question_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a backward-compatible copy of a historical question_traces.jsonl record."""
    normalized = dict(record)
    if all(
        k in normalized
        for k in (
            "generation_outcome",
            "semantic_outcome",
            "controller_abstained",
            "llm_abstained",
            "abstained",
            "zero_expected_facts",
            "insufficient_annotation",
        )
    ):
        return normalized

    final_action = normalized.get("final_action")
    raw_answer = normalized.get("final_answer")
    answerable = bool(normalized.get("answerability", True))
    verdict = normalized.get("verdict")
    matched = normalized.get("matched_facts")
    required = normalized.get("required_facts")
    if required is None and isinstance(normalized.get("expected_facts"), list):
        required = len(normalized["expected_facts"])

    summary = classify_evaluation_outcome(
        final_action=final_action,
        answer_text=raw_answer if isinstance(raw_answer, str) else None,
        answerable=answerable,
        verdict=verdict,
        claims=None,
        matched_facts=matched,
        required_facts=required,
        generation_outcome=normalized.get("generation_outcome"),
        semantic_outcome=normalized.get("semantic_outcome"),
        zero_expected_facts=normalized.get("zero_expected_facts"),
        insufficient_annotation=normalized.get("insufficient_annotation"),
    )
    normalized.setdefault("generation_outcome", summary.generation_outcome)
    normalized.setdefault("semantic_outcome", summary.semantic_outcome)
    normalized.setdefault("controller_abstained", summary.controller_abstained)
    normalized.setdefault("llm_abstained", summary.llm_abstained)
    normalized.setdefault("abstained", summary.abstained)
    normalized.setdefault("zero_expected_facts", summary.zero_expected_facts)
    normalized.setdefault("insufficient_annotation", summary.insufficient_annotation)
    return normalized

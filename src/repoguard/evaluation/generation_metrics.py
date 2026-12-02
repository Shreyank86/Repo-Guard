"""Generation-quality evaluation metrics for RepoGuard RAG and RL outputs.

Provides reproducible evaluation for:
1. Faithfulness: AST/evidence-supported claim fraction over extracted claims.
2. Answer Relevance: Rubric-based (0-4) human-reviewed or modular evaluation.
3. Answer Correctness: Fact-level matching against BenchmarkCase.expected_facts.
"""

from __future__ import annotations

import datetime as dt
import logging
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from repoguard.schemas import IndexArtifacts
from repoguard.verification import (
    Claim,
    ClaimType,
    ClaimVerdict,
    ReasonCode,
    VerdictStatus,
    VerificationResult,
    extract_claims,
    verify,
)

logger = logging.getLogger(__name__)

GENERATION_EVALUATION_CODE_VERSION = "1.0.0"
GENERATION_METRICS_VERSION = "1.0.0"
ANSWER_RELEVANCE_RUBRIC_VERSION = "1.0"

ANSWER_RELEVANCE_RUBRIC: dict[int, str] = {
    0: "Completely irrelevant",
    1: "Mostly irrelevant",
    2: "Partially relevant",
    3: "Relevant",
    4: "Directly and completely answers the question",
}

_DEFINITIONS = {ClaimType.CLASS_EXISTS, ClaimType.FUNCTION_EXISTS, ClaimType.SYMBOL_EXISTS}


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


def _safe_git_commit(root: Path | None = None) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root) if root is not None else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = proc.stdout.strip()
        return commit if proc.returncode == 0 and commit else None
    except Exception:
        return None


def matches_expected_fact(expected: Claim, item: ClaimVerdict, index: IndexArtifacts) -> bool:
    """Match a verified ClaimVerdict against an expected benchmark fact."""
    claim = item.claim
    if claim is None or item.status != VerdictStatus.VERIFIED:
        return False
    if expected.file is not None and claim.file != expected.file:
        return False
    generic_definition = (
        expected.type in _DEFINITIONS
        and claim.type in _DEFINITIONS
        and ClaimType.SYMBOL_EXISTS in (expected.type, claim.type)
    )
    if expected.type != claim.type and not generic_definition:
        return False
    if expected.type == ClaimType.FILE_EXISTS:
        return True
    if expected.type == ClaimType.IMPORTS:
        return claim.module == expected.module

    identities = {evidence.qualified_name for evidence in item.evidence}
    if expected.type == ClaimType.CALLS:
        if expected.callee is None:
            return False
        gold_sites = {
            (edge.file, edge.line)
            for edge in index.callers_of(expected.callee)
            if edge.caller == expected.caller and edge.callee_qualified == expected.callee
        }
        return identities == {expected.callee} and any(
            (evidence.file, evidence.line) in gold_sites for evidence in item.evidence
        )

    return identities == {expected.symbol} and claim.parameter == expected.parameter


class AnswerRelevanceReview(BaseModel):
    """Single human-reviewed Answer Relevance judgment under the 0-4 rubric."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    score: int = Field(ge=0, le=4)
    system: str | None = None
    rubric_version: str = ANSWER_RELEVANCE_RUBRIC_VERSION
    reviewer: str | None = None
    rationale: str = ""


class RelevanceScore(BaseModel):
    """Output returned by a RelevanceEvaluator implementation."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=4.0)
    method: Literal["human_reviewed", "automated"] = "human_reviewed"
    rubric_version: str = ANSWER_RELEVANCE_RUBRIC_VERSION
    rationale: str = ""


class RelevanceEvaluator(Protocol):
    """Modular interface allowing human or future automated relevance scorers."""

    method: Literal["human_reviewed", "automated"]
    rubric_version: str

    def score_case(
        self,
        *,
        case_id: str,
        system: str,
        question: str,
        answer: str,
        abstained: bool,
    ) -> RelevanceScore | None:
        """Return a 0-4 RelevanceScore or None if unmeasured."""


class HumanReviewedRelevanceEvaluator:
    """Lookup evaluator backed by human-reviewed AnswerRelevanceReview records."""

    method: Literal["human_reviewed", "automated"] = "human_reviewed"

    def __init__(
        self,
        reviews: Iterable[AnswerRelevanceReview] = (),
        rubric_version: str = ANSWER_RELEVANCE_RUBRIC_VERSION,
    ) -> None:
        self.rubric_version = rubric_version
        self._by_system_and_case: dict[tuple[str | None, str], AnswerRelevanceReview] = {}
        for rev in reviews:
            if rev.rubric_version != self.rubric_version:
                raise ValueError(
                    f"Relevance review for {rev.case_id!r} uses rubric_version="
                    f"{rev.rubric_version!r}, expected {self.rubric_version!r}."
                )
            key = (rev.system, rev.case_id)
            if key in self._by_system_and_case:
                raise ValueError(f"Duplicate relevance review for {key!r}.")
            self._by_system_and_case[key] = rev

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        rubric_version: str = ANSWER_RELEVANCE_RUBRIC_VERSION,
    ) -> HumanReviewedRelevanceEvaluator:
        reviews: list[AnswerRelevanceReview] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    reviews.append(AnswerRelevanceReview.model_validate_json(line))
        return cls(reviews=reviews, rubric_version=rubric_version)

    def score_case(
        self,
        *,
        case_id: str,
        system: str,
        question: str,
        answer: str,
        abstained: bool,
    ) -> RelevanceScore | None:
        _ = (question, answer)
        if abstained:
            return None
        review = self._by_system_and_case.get((system, case_id))
        if review is None:
            review = self._by_system_and_case.get((None, case_id))
        if review is None:
            return None
        return RelevanceScore(
            score=float(review.score),
            method="human_reviewed",
            rubric_version=review.rubric_version,
            rationale=review.rationale,
        )


class GenerationCaseInput(BaseModel):
    """Canonical per-case input to generation-quality evaluation."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    repository_id: str
    question: str
    answer: str
    abstained: bool
    answerable: bool
    expected_facts: list[Claim] = Field(default_factory=list)
    claims: list[Claim] | None = None
    verification: VerificationResult | None = None
    has_evidence: bool = True
    system: str = "default"


class FaithfulnessCaseResult(BaseModel):
    """Claim-level faithfulness result for a single case."""

    model_config = ConfigDict(extra="forbid")

    evaluated: bool
    score: float | None = None
    status: Literal[
        "fully_verified",
        "partially_verified",
        "all_refuted",
        "unverifiable",
        "abstained",
        "empty_answer",
        "zero_extracted_claims",
    ]
    total_claims: int = 0
    verified_claims: int = 0
    refuted_claims: int = 0
    unverifiable_claims: int = 0
    unindexed_doc_claims: int = 0
    has_evidence: bool = True
    reason: str = ""


class CorrectnessCaseResult(BaseModel):
    """Fact-level correctness result for a single case."""

    model_config = ConfigDict(extra="forbid")

    evaluated: bool
    score: float | None = None
    classification: Literal[
        "fully_correct",
        "partially_correct",
        "incorrect",
        "unverifiable",
        "abstained",
        "unanswerable",
        "empty_expected_facts",
    ]
    expected_facts: int = 0
    matched_facts: int = 0
    missing_facts: int = 0
    missing_fact_details: list[dict[str, Any]] = Field(default_factory=list)
    contradictory: bool = False
    extra_unsupported_claims: int = 0
    reason: str = ""


class GenerationCaseEvaluation(BaseModel):
    """Combined per-case generation evaluation across Faithfulness, Relevance, and Correctness."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    repository_id: str
    system: str
    abstained: bool
    answerable: bool
    faithfulness: FaithfulnessCaseResult
    relevance: RelevanceScore | None = None
    correctness: CorrectnessCaseResult
    verdicts: list[ClaimVerdict] = Field(default_factory=list)


def _resolve_verification(
    case: GenerationCaseInput,
    index: IndexArtifacts,
) -> VerificationResult:
    if case.abstained:
        return VerificationResult(verdict="unsupported", claims=[], unsupported_names=[])
    if case.verification is not None:
        return case.verification
    if not case.answer.strip():
        return VerificationResult(verdict="unsupported", claims=[], unsupported_names=[])
    raw_claims = case.claims if case.claims is not None else extract_claims(case.answer)
    deduped = list(dict.fromkeys(raw_claims))
    return verify(deduped, index)


def evaluate_case_faithfulness(
    case: GenerationCaseInput,
    verification: VerificationResult,
) -> FaithfulnessCaseResult:
    """Compute Faithfulness for one generated answer without duplicating verification logic."""
    if case.abstained:
        return FaithfulnessCaseResult(
            evaluated=False,
            score=None,
            status="abstained",
            has_evidence=case.has_evidence,
            reason="abstained",
        )

    if not case.answer.strip():
        return FaithfulnessCaseResult(
            evaluated=False,
            score=None,
            status="empty_answer",
            has_evidence=case.has_evidence,
            reason="empty_answer",
        )

    total_claims = len(verification.claims)
    if total_claims == 0:
        return FaithfulnessCaseResult(
            evaluated=False,
            score=None,
            status="zero_extracted_claims",
            has_evidence=case.has_evidence,
            reason="zero_extracted_claims",
        )

    verified = sum(1 for item in verification.claims if item.status == VerdictStatus.VERIFIED)
    refuted = sum(1 for item in verification.claims if item.status == VerdictStatus.REFUTED)
    unverifiable = sum(
        1 for item in verification.claims if item.status == VerdictStatus.UNVERIFIABLE
    )
    unindexed_docs = sum(
        1
        for item in verification.claims
        if item.status == VerdictStatus.UNVERIFIABLE
        and item.reason_code == ReasonCode.FILE_UNINDEXED
    )

    score = float(verified) / float(total_claims)
    if verified == total_claims:
        status: Literal[
            "fully_verified",
            "partially_verified",
            "all_refuted",
            "unverifiable",
        ] = "fully_verified"
    elif refuted == total_claims:
        status = "all_refuted"
    elif verified > 0:
        status = "partially_verified"
    else:
        status = "unverifiable"

    return FaithfulnessCaseResult(
        evaluated=True,
        score=score,
        status=status,
        total_claims=total_claims,
        verified_claims=verified,
        refuted_claims=refuted,
        unverifiable_claims=unverifiable,
        unindexed_doc_claims=unindexed_docs,
        has_evidence=case.has_evidence,
    )


def evaluate_case_correctness(
    case: GenerationCaseInput,
    verification: VerificationResult,
    index: IndexArtifacts,
) -> CorrectnessCaseResult:
    """Compute Answer Correctness against BenchmarkCase.expected_facts."""
    if case.abstained:
        return CorrectnessCaseResult(
            evaluated=False,
            score=None,
            classification="abstained",
            expected_facts=len(case.expected_facts),
            reason="abstained",
        )

    if not case.answerable:
        return CorrectnessCaseResult(
            evaluated=False,
            score=None,
            classification="unanswerable",
            expected_facts=len(case.expected_facts),
            reason="unanswerable_trap_answered",
        )

    expected_count = len(case.expected_facts)
    if expected_count == 0:
        return CorrectnessCaseResult(
            evaluated=False,
            score=None,
            classification="empty_expected_facts",
            expected_facts=0,
            reason="empty_expected_facts",
        )

    if not case.answer.strip():
        return CorrectnessCaseResult(
            evaluated=True,
            score=0.0,
            classification="incorrect",
            expected_facts=expected_count,
            matched_facts=0,
            missing_facts=expected_count,
            missing_fact_details=[fact.model_dump(mode="json") for fact in case.expected_facts],
            reason="empty_answer",
        )

    matched_indices: set[int] = set()
    used_claim_indices: set[int] = set()
    for c_idx, item in enumerate(verification.claims):
        for f_idx, fact in enumerate(case.expected_facts):
            if f_idx not in matched_indices and matches_expected_fact(fact, item, index):
                matched_indices.add(f_idx)
                used_claim_indices.add(c_idx)
                break

    matched_count = len(matched_indices)
    missing_details = [
        fact.model_dump(mode="json")
        for idx, fact in enumerate(case.expected_facts)
        if idx not in matched_indices
    ]
    has_refuted = any(item.status == VerdictStatus.REFUTED for item in verification.claims)
    has_unverifiable = any(
        item.status == VerdictStatus.UNVERIFIABLE for item in verification.claims
    )
    extra_unsupported = sum(
        1
        for c_idx, item in enumerate(verification.claims)
        if c_idx not in used_claim_indices and item.status != VerdictStatus.VERIFIED
    )

    score = float(matched_count) / float(expected_count)

    if has_refuted:
        classification: Literal[
            "fully_correct", "partially_correct", "incorrect", "unverifiable"
        ] = "incorrect"
        reason = "contradictory_or_refuted_claim"
    elif matched_count == expected_count and not has_unverifiable:
        classification = "fully_correct"
        reason = "all_expected_facts_matched"
    elif matched_count > 0:
        classification = "partially_correct"
        reason = (
            "matched_facts_with_unverifiable_claims"
            if matched_count == expected_count
            else "partial_expected_facts_matched"
        )
    elif len(verification.claims) == 0 or has_unverifiable:
        classification = "unverifiable"
        reason = (
            "zero_extracted_claims"
            if len(verification.claims) == 0
            else "unverifiable_claims_no_fact_match"
        )
    else:
        classification = "incorrect"
        reason = "irrelevant_claims_only"

    return CorrectnessCaseResult(
        evaluated=True,
        score=score,
        classification=classification,
        expected_facts=expected_count,
        matched_facts=matched_count,
        missing_facts=expected_count - matched_count,
        missing_fact_details=missing_details,
        contradictory=has_refuted,
        extra_unsupported_claims=extra_unsupported,
        reason=reason,
    )


def summarize_generation_evaluations(
    evaluations: Sequence[GenerationCaseEvaluation],
    *,
    relevance_method: Literal["human_reviewed", "automated", "not_measured"] = "not_measured",
    rubric_version: str = ANSWER_RELEVANCE_RUBRIC_VERSION,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate case-level Faithfulness, Answer Relevance, and Answer Correctness metrics."""
    total_cases = len(evaluations)
    generated = [ev for ev in evaluations if not ev.abstained]
    total_answers = len(generated)
    abstained_answers = total_cases - total_answers
    unanswerable_answers = sum(1 for ev in evaluations if not ev.answerable)

    # Metric 1: Faithfulness
    f_evaluated = [ev.faithfulness for ev in generated if ev.faithfulness.evaluated]
    f_scores = [res.score for res in f_evaluated if res.score is not None]
    mean_faithfulness = float(fmean(f_scores)) if f_scores else None
    total_claims = sum(ev.faithfulness.total_claims for ev in generated)
    verified_claims = sum(ev.faithfulness.verified_claims for ev in generated)
    refuted_claims = sum(ev.faithfulness.refuted_claims for ev in generated)
    unverifiable_claims = sum(ev.faithfulness.unverifiable_claims for ev in generated)
    unindexed_doc_claims = sum(ev.faithfulness.unindexed_doc_claims for ev in generated)
    answers_with_claims = len(f_evaluated)
    answers_zero_claims = total_answers - answers_with_claims
    claim_extraction_coverage = _ratio(answers_with_claims, total_answers)
    answers_missing_evidence = sum(1 for ev in generated if not ev.faithfulness.has_evidence)

    unevaluable_reasons = dict(
        sorted(
            Counter(
                ev.faithfulness.reason or ev.faithfulness.status
                for ev in generated
                if not ev.faithfulness.evaluated
            ).items()
        )
    )

    # Metric 2: Answer Relevance
    rel_scores = [ev.relevance.score for ev in generated if ev.relevance is not None]
    mean_relevance = float(fmean(rel_scores)) if rel_scores else None
    score_dist = {str(score): 0 for score in range(5)}
    for ev in generated:
        if ev.relevance is not None:
            bucket = int(round(ev.relevance.score))
            if str(bucket) in score_dist:
                score_dist[str(bucket)] += 1
    actual_rel_method: Literal["human_reviewed", "automated", "not_measured"] = (
        relevance_method if rel_scores else "not_measured"
    )
    if rel_scores and any(
        ev.relevance is not None and ev.relevance.method == "automated" for ev in generated
    ):
        actual_rel_method = "automated"

    # Metric 3: Answer Correctness
    c_evaluated = [ev.correctness for ev in generated if ev.correctness.evaluated]
    c_scores = [res.score for res in c_evaluated if res.score is not None]
    mean_correctness = float(fmean(c_scores)) if c_scores else None
    total_expected_facts = sum(res.expected_facts for res in c_evaluated)
    total_matched_facts = sum(res.matched_facts for res in c_evaluated)
    total_missing_facts = sum(res.missing_facts for res in c_evaluated)

    fully_correct = sum(1 for res in c_evaluated if res.classification == "fully_correct")
    partially_correct = sum(1 for res in c_evaluated if res.classification == "partially_correct")
    incorrect = sum(1 for res in c_evaluated if res.classification == "incorrect")
    unverifiable_answers = sum(1 for res in c_evaluated if res.classification == "unverifiable")
    empty_expected_facts = sum(
        1 for ev in generated if ev.correctness.classification == "empty_expected_facts"
    )
    answered_unanswerable = sum(
        1 for ev in generated if ev.correctness.classification == "unanswerable"
    )

    evaluated_answers = sum(
        1
        for ev in generated
        if ev.faithfulness.evaluated or ev.correctness.evaluated or ev.relevance is not None
    )

    return {
        "faithfulness": mean_faithfulness,
        "answer_relevance": mean_relevance,
        "answer_correctness": mean_correctness,
        "claim_extraction_coverage": claim_extraction_coverage,
        "total_answers": total_answers,
        "evaluated_answers": evaluated_answers,
        "abstained_answers": abstained_answers,
        "unanswerable_answers": unanswerable_answers,
        "total_cases": total_cases,
        "evaluation_status": {
            "faithfulness": "automated" if mean_faithfulness is not None else "not_measured",
            "answer_relevance": actual_rel_method,
            "answer_correctness": "automated" if mean_correctness is not None else "not_measured",
        },
        "faithfulness_details": {
            "mean_faithfulness": mean_faithfulness,
            "micro_faithfulness": _ratio(verified_claims, total_claims),
            "total_generated_answers": total_answers,
            "answers_with_extracted_claims": answers_with_claims,
            "answers_with_zero_claims": answers_zero_claims,
            "claim_extraction_failures": answers_zero_claims,
            "claim_extraction_coverage": claim_extraction_coverage,
            "total_claims_evaluated": total_claims,
            "verified_claims": verified_claims,
            "refuted_claims": refuted_claims,
            "unverifiable_claims": unverifiable_claims,
            "unindexed_or_doc_claims": unindexed_doc_claims,
            "answers_with_missing_evidence": answers_missing_evidence,
            "unevaluable_answers": answers_zero_claims,
            "unevaluable_reasons": unevaluable_reasons,
        },
        "answer_relevance_details": {
            "mean_answer_relevance": mean_relevance,
            "scale": "0-4",
            "score_distribution": score_dist,
            "evaluated_answers": len(rel_scores),
            "unanswered_or_abstained_cases": abstained_answers,
            "missing_relevance_reviews": total_answers - len(rel_scores),
            "evaluation_method": actual_rel_method,
            "rubric_version": rubric_version,
        },
        "answer_correctness_details": {
            "mean_answer_correctness": mean_correctness,
            "averaging": "macro",
            "micro_answer_correctness": _ratio(total_matched_facts, total_expected_facts),
            "evaluated_answers": len(c_evaluated),
            "fully_correct_answers": fully_correct,
            "partially_correct_answers": partially_correct,
            "incorrect_answers": incorrect,
            "unverifiable_answers": unverifiable_answers,
            "empty_expected_facts_answers": empty_expected_facts,
            "answered_unanswerable_answers": answered_unanswerable,
            "expected_facts": total_expected_facts,
            "matched_facts": total_matched_facts,
            "missing_expected_facts": total_missing_facts,
        },
        "metadata": {
            "evaluation_code_version": GENERATION_EVALUATION_CODE_VERSION,
            "metric_implementation_version": GENERATION_METRICS_VERSION,
            "relevance_rubric_version": rubric_version,
            "evaluated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            **(metadata or {}),
        },
    }


def evaluate_generation(
    cases: Sequence[GenerationCaseInput],
    indexes: dict[str, IndexArtifacts],
    *,
    relevance_evaluator: RelevanceEvaluator | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Faithfulness, Answer Relevance, and Answer Correctness across cases."""
    case_results: list[GenerationCaseEvaluation] = []
    for case in cases:
        index = indexes[case.repository_id]
        verification = _resolve_verification(case, index)
        faithfulness = evaluate_case_faithfulness(case, verification)
        correctness = evaluate_case_correctness(case, verification, index)
        relevance = (
            relevance_evaluator.score_case(
                case_id=case.case_id,
                system=case.system,
                question=case.question,
                answer=case.answer,
                abstained=case.abstained,
            )
            if relevance_evaluator is not None
            else None
        )
        case_results.append(
            GenerationCaseEvaluation(
                case_id=case.case_id,
                repository_id=case.repository_id,
                system=case.system,
                abstained=case.abstained,
                answerable=case.answerable,
                faithfulness=faithfulness,
                relevance=relevance,
                correctness=correctness,
                verdicts=verification.claims,
            )
        )

    rel_method: Literal["human_reviewed", "automated", "not_measured"] = (
        relevance_evaluator.method if relevance_evaluator is not None else "not_measured"
    )
    rubric_ver = (
        relevance_evaluator.rubric_version
        if relevance_evaluator is not None
        else ANSWER_RELEVANCE_RUBRIC_VERSION
    )
    summary = summarize_generation_evaluations(
        case_results,
        relevance_method=rel_method,
        rubric_version=rubric_ver,
        metadata=metadata,
    )
    summary["cases"] = [item.model_dump(mode="json") for item in case_results]
    return summary


def build_reproducibility_metadata(
    *,
    dataset_name: str,
    dataset_version: str | None = None,
    repository_commits: dict[str, str | None] | None = None,
    model_name: str | None = None,
    model_revision: str | None = None,
    prompt_version: str | None = None,
    index_ids: dict[str, str] | None = None,
    evaluated_cases: int = 0,
    excluded_or_unevaluable_cases: int = 0,
    rubric_version: str = ANSWER_RELEVANCE_RUBRIC_VERSION,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build standard reproducibility metadata dictionary for evaluation reports."""
    return {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "repository_commits": repository_commits or {},
        "model_name": model_name,
        "model_revision": model_revision,
        "prompt_version": prompt_version,
        "index_ids": index_ids or {},
        "evaluation_code_version": GENERATION_EVALUATION_CODE_VERSION,
        "metric_implementation_version": GENERATION_METRICS_VERSION,
        "relevance_rubric_version": rubric_version,
        "git_commit": _safe_git_commit(root),
        "evaluation_date": dt.datetime.now(dt.timezone.utc).isoformat(),
        "evaluated_cases": evaluated_cases,
        "excluded_or_unevaluable_cases": excluded_or_unevaluable_cases,
    }

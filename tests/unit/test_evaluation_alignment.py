"""Focused unit tests for Phase 4A evaluation and trace alignment."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from repoguard.agent.action_executor import GenerationOutcome, classify_generation_outcome
from repoguard.agent.cache import OperationCache
from repoguard.agent.environment import RepoGuardEnv, SemanticOutcome
from repoguard.evaluation.outcome_alignment import (
    classify_evaluation_outcome,
    normalize_historical_question_record,
)
from repoguard.llm import LLMService
from repoguard.schemas import GenerationResult, RLAction
from repoguard.verification.models import Claim, ClaimType, ClaimVerdict, VerdictStatus

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate_rl, run_phase2_baselines, run_pilot_20  # noqa: E402


def _verdict(status: VerdictStatus, symbol: str = "pkg.app.BaseService") -> ClaimVerdict:
    return ClaimVerdict(
        claim=Claim(type=ClaimType.CLASS_EXISTS, symbol=symbol, file="pkg/app.py"),
        status=status,
        reason="test",
    )


def test_controller_abstention_answerable_and_unanswerable() -> None:
    ans = classify_evaluation_outcome(
        final_action=RLAction.ABSTAIN,
        answer_text="The repository does not contain sufficient evidence.",
        answerable=True,
    )
    assert ans.controller_abstained is True
    assert ans.llm_abstained is False
    assert ans.abstained is True
    assert ans.generation_outcome is None
    assert ans.semantic_outcome == SemanticOutcome.CONTROLLER_ABSTAIN.value
    assert ans.correctness_outcome == "controller_abstained_answerable"
    assert ans.hallucination_outcome is False

    unans = classify_evaluation_outcome(
        final_action=RLAction.ABSTAIN,
        answer_text="The repository does not contain sufficient evidence.",
        answerable=False,
    )
    assert unans.controller_abstained is True
    assert unans.abstained is True
    assert unans.correctness_outcome == "controller_abstained_unanswerable"
    assert unans.hallucination_outcome is False


@pytest.mark.parametrize("answerable,expected_corr", [(True, "llm_abstained_answerable"), (False, "llm_abstained_unanswerable")])
def test_explicit_llm_abstention_answerable_and_unanswerable(
    answerable: bool, expected_corr: str
) -> None:
    res = classify_evaluation_outcome(
        final_action=RLAction.ANSWER_WITH_EVIDENCE,
        answer_text="ABSTAIN: The provided passages do not mention `Ghost`.",
        answerable=answerable,
        verdict="unsupported",
        claims=[],
    )
    assert res.controller_abstained is False
    assert res.llm_abstained is True
    assert res.abstained is True
    assert res.generation_outcome == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert res.semantic_outcome == SemanticOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert res.correctness_outcome == expected_corr
    assert res.hallucination_outcome is False


@pytest.mark.parametrize("bad_text", ["", "   \n\t  "])
def test_empty_or_malformed_generation(bad_text: str) -> None:
    res = classify_evaluation_outcome(
        final_action=RLAction.ANSWER,
        answer_text=bad_text,
        answerable=True,
        verdict="unsupported",
        claims=[],
    )
    assert res.abstained is False
    assert res.llm_abstained is False
    assert res.generation_outcome == GenerationOutcome.EMPTY_OR_MALFORMED.value
    assert res.semantic_outcome == SemanticOutcome.MALFORMED_GENERATION.value
    assert res.correctness_outcome == "malformed_generation"
    assert res.hallucination_outcome is False


def test_substantive_zero_claims_is_not_hallucination() -> None:
    res = classify_evaluation_outcome(
        final_action=RLAction.ANSWER,
        answer_text="It handles startup and configuration loading.",
        answerable=False,
        verdict="unsupported",
        claims=[],
    )
    assert res.abstained is False
    assert res.generation_outcome == GenerationOutcome.SUBSTANTIVE_ANSWER.value
    assert res.semantic_outcome == SemanticOutcome.CLAIM_EXTRACTION_FAILURE.value
    assert res.correctness_outcome == "claim_extraction_failure"
    assert res.hallucination_outcome is False


def test_correct_partial_unsupported_refuted_and_inconclusive() -> None:
    correct = classify_evaluation_outcome(
        final_action=RLAction.ANSWER_WITH_EVIDENCE,
        answer_text="Class `pkg.app.BaseService` is defined in `pkg/app.py`.",
        answerable=True,
        verdict="verified",
        claims=[_verdict(VerdictStatus.VERIFIED)],
        matched_facts=1,
        required_facts=1,
    )
    assert correct.correctness_outcome == "full"
    assert correct.semantic_outcome == SemanticOutcome.CORRECT_ANSWER.value
    assert correct.hallucination_outcome is False

    partial = classify_evaluation_outcome(
        final_action=RLAction.ANSWER_WITH_EVIDENCE,
        answer_text="Class `pkg.app.BaseService` is defined in `pkg/app.py`.",
        answerable=True,
        verdict="verified",
        claims=[_verdict(VerdictStatus.VERIFIED)],
        matched_facts=1,
        required_facts=2,
    )
    assert partial.correctness_outcome == "partial"
    assert partial.semantic_outcome == SemanticOutcome.PARTIALLY_SUPPORTED_ANSWER.value
    assert partial.hallucination_outcome is False

    unsupported = classify_evaluation_outcome(
        final_action=RLAction.ANSWER,
        answer_text="Function `pkg.config.load_config` exists in `pkg/config.py`.",
        answerable=True,
        verdict="verified",
        claims=[_verdict(VerdictStatus.VERIFIED, "pkg.config.load_config")],
        matched_facts=0,
        required_facts=1,
    )
    assert unsupported.correctness_outcome == "unsupported"
    assert unsupported.semantic_outcome == SemanticOutcome.UNSUPPORTED_ANSWER.value
    assert unsupported.hallucination_outcome is False

    refuted = classify_evaluation_outcome(
        final_action=RLAction.ANSWER,
        answer_text="Class `pkg.app.Ghost` is defined in `pkg/app.py`.",
        answerable=True,
        verdict="unsupported",
        claims=[_verdict(VerdictStatus.REFUTED, "pkg.app.Ghost")],
        matched_facts=0,
        required_facts=1,
    )
    assert refuted.correctness_outcome == "refuted"
    assert refuted.semantic_outcome == SemanticOutcome.REFUTED_ANSWER.value
    assert refuted.hallucination_outcome is True

    inc_unv = classify_evaluation_outcome(
        final_action=RLAction.ANSWER,
        answer_text="Function `foo` is defined in `unindexed/mod.py`.",
        answerable=True,
        verdict="unsupported",
        claims=[_verdict(VerdictStatus.UNVERIFIABLE, "foo")],
        matched_facts=0,
        required_facts=1,
    )
    assert inc_unv.correctness_outcome == "inconclusive_verification"
    assert inc_unv.hallucination_outcome is False

    inc_zero_facts = classify_evaluation_outcome(
        final_action=RLAction.ANSWER,
        answer_text="Class `pkg.app.BaseService` is defined in `pkg/app.py`.",
        answerable=True,
        verdict="verified",
        claims=[_verdict(VerdictStatus.VERIFIED)],
        matched_facts=0,
        required_facts=0,
    )
    assert inc_zero_facts.correctness_outcome == "inconclusive_verification"
    assert inc_zero_facts.zero_expected_facts is True
    assert inc_zero_facts.insufficient_annotation is True
    assert inc_zero_facts.hallucination_outcome is False


def test_overall_abstained_counted_once_and_historical_compatibility() -> None:
    # Even if answer_text starts with ABSTAIN while controller chose RLAction.ABSTAIN,
    # controller_abstained takes precedence and overall abstained is a single bool.
    both = classify_evaluation_outcome(
        final_action=RLAction.ABSTAIN,
        answer_text="ABSTAIN: cannot answer",
        answerable=False,
    )
    assert both.controller_abstained is True
    assert both.llm_abstained is False
    assert both.abstained is True
    assert sum([1 for r in [both] if r.abstained]) == 1

    # Historical trace record lacking new Phase 4A fields
    hist = {
        "case_id": "c_hist_1",
        "answerability": False,
        "final_action": "ANSWER_WITH_EVIDENCE",
        "final_answer": "ABSTAIN\nInsufficient repository evidence.",
        "verdict": "unsupported",
        "matched_facts": 0,
        "required_facts": 0,
    }
    norm = normalize_historical_question_record(hist)
    assert norm["generation_outcome"] == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert norm["semantic_outcome"] == SemanticOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert norm["controller_abstained"] is False
    assert norm["llm_abstained"] is True
    assert norm["abstained"] is True

    # Historical unsupported record without claims or ABSTAIN text -> "unknown", not fabricated
    hist_unk = {
        "case_id": "c_hist_2",
        "answerability": True,
        "final_action": "ANSWER",
        "final_answer": "Some answer text.",
        "verdict": "unsupported",
        "matched_facts": 0,
        "required_facts": 1,
    }
    norm_unk = normalize_historical_question_record(hist_unk)
    assert norm_unk["semantic_outcome"] == "unknown"
    assert norm_unk["abstained"] is False


def test_run_pilot_20_persists_generation_and_semantic_outcomes(
    ci_benchmark_workspace, tmp_path: Path
) -> None:
    cases, indexes, repos_dir, _ = ci_benchmark_workspace
    unans_case = next(c for c in cases if not c.answerable)

    class _AbstainLLM(LLMService):
        def __init__(self) -> None:
            super().__init__(mock_mode=True)

        def generate(self, prompt: str, **kwargs) -> GenerationResult:
            _ = (prompt, kwargs)
            return GenerationResult(
                text="ABSTAIN: Symbol not present in repository.",
                prompt_tokens=15,
                completion_tokens=8,
                total_tokens=23,
                model_name="AbstainMock",
                is_mock=True,
            )

    llm = _AbstainLLM()
    env = RepoGuardEnv(
        benchmark_cases=[unans_case],
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=llm,
    )
    cache = OperationCache(db_path=tmp_path / "cache.db")
    step_path = tmp_path / "step_traces.jsonl"
    q_path = tmp_path / "question_traces.jsonl"

    q_rec = run_pilot_20._run_episode(
        pilot_run_id="test_run",
        stage="stage_c",
        episode_id="ep_test_1",
        case=unans_case,
        case_idx=0,
        env=env,
        index_obj=indexes[unans_case.repository_id],
        llm_info=llm.runtime_info(),
        cache=cache,
        checkpoint_id="ckpt_test",
        checkpoint_origin="test",
        select_fn=lambda _obs, _mask: (
            [0.0] * 6,
            3,
            {"epsilon": 0.0, "is_exploratory": False, "is_greedy": True},
        ),
        on_step_fn=None,
        step_trace_path=step_path,
        question_trace_path=q_path,
        drive_dir=None,
        risk_lambda=5.0,
        episode_seed=42,
    )

    assert q_rec["final_action"] == RLAction.ANSWER.value
    assert q_rec["generation_outcome"] == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert q_rec["semantic_outcome"] == SemanticOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert q_rec["controller_abstained"] is False
    assert q_rec["llm_abstained"] is True
    assert q_rec["abstained"] is True
    assert q_rec["hallucination_outcome"] is False
    assert q_rec["correctness_outcome"] == "llm_abstained_unanswerable"

    step_rows = [json.loads(line) for line in step_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(step_rows) == 1
    assert step_rows[0]["generation_outcome"] == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert step_rows[0]["semantic_outcome"] == SemanticOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert step_rows[0]["llm_abstained"] is True
    assert step_rows[0]["abstained"] is True


def test_consistency_across_pilot_evaluate_rl_and_baselines() -> None:
    samples = [
        "ABSTAIN",
        "ABSTAIN: Not enough evidence.",
        "**ABSTAIN** - Unknown symbol.",
        "I must abstain from guessing.",
    ]
    for sample in samples:
        expected = classify_generation_outcome(sample) == GenerationOutcome.EXPLICIT_LLM_ABSTAIN
        assert run_pilot_20._detect_textual_abstain(sample) is expected
        eval_summary = classify_evaluation_outcome(
            final_action=RLAction.ANSWER,
            answer_text=sample,
            answerable=False,
        )
        assert eval_summary.llm_abstained is expected
        assert hasattr(evaluate_rl, "classify_evaluation_outcome")
        assert hasattr(run_phase2_baselines, "classify_generation_outcome")
        with patch.object(
            run_phase2_baselines,
            "classify_generation_outcome",
            wraps=classify_generation_outcome,
        ) as wrapped:
            assert (
                run_phase2_baselines.classify_generation_outcome(sample)
                == GenerationOutcome.EXPLICIT_LLM_ABSTAIN
            ) is expected
            assert wrapped.called

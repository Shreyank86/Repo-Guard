"""Focused unit tests for Phase 2 GenerationOutcome classification."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from repoguard.agent.action_executor import (
    ActionExecutor,
    GenerationOutcome,
    classify_generation_outcome,
)
from repoguard.agent.environment import RepoGuardEnv
from repoguard.llm import LLMService
from repoguard.retrieval.retriever import Retriever
from repoguard.schemas import GenerationResult, RLAction


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ABSTAIN", GenerationOutcome.EXPLICIT_LLM_ABSTAIN),
        ("ABSTAIN: Insufficient evidence.", GenerationOutcome.EXPLICIT_LLM_ABSTAIN),
        ("  \n  ABSTAIN The symbol is missing.", GenerationOutcome.EXPLICIT_LLM_ABSTAIN),
        ("**ABSTAIN** - Cannot verify.", GenerationOutcome.EXPLICIT_LLM_ABSTAIN),
        ("I must abstain from guessing.", GenerationOutcome.SUBSTANTIVE_ANSWER),
        ("The function `foo` does not abstain; it returns 1.", GenerationOutcome.SUBSTANTIVE_ANSWER),
        ("Class `BaseService` is defined in `pkg/app.py`.", GenerationOutcome.SUBSTANTIVE_ANSWER),
        ("", GenerationOutcome.EMPTY_OR_MALFORMED),
        ("   \n\t  ", GenerationOutcome.EMPTY_OR_MALFORMED),
        (None, GenerationOutcome.EMPTY_OR_MALFORMED),
    ],
)
def test_classify_generation_outcome(text: str | None, expected: GenerationOutcome) -> None:
    assert classify_generation_outcome(text) == expected


def test_env_skips_claim_extraction_on_explicit_abstain_and_preserves_raw_text(
    ci_benchmark_workspace,
) -> None:
    cases, indexes, _, _ = ci_benchmark_workspace

    class _ForcedLLM(LLMService):
        def __init__(self, forced_text: str) -> None:
            super().__init__(mock_mode=True)
            self._forced_text = forced_text

        def generate(self, prompt: str, **kwargs) -> GenerationResult:
            _ = (prompt, kwargs)
            return GenerationResult(
                text=self._forced_text,
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                model_name="ForcedMock",
                is_mock=True,
            )

    raw_abstain = "ABSTAIN The class `BaseService` is not in evidence."
    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        llm_service=_ForcedLLM(raw_abstain),
    )
    env.reset(case_index=0, risk_lambda=1.0)
    with patch("repoguard.agent.environment.extract_claims") as mock_extract:
        _, _, done, _, info = env.step(RLAction.ANSWER)
    assert done is True
    assert not mock_extract.called
    assert info["generation_outcome"] == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert env.last_draft_text == raw_abstain
    assert info["claim_count"] == 0

    # Substantive answer DOES call extract_claims
    env_sub = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        llm_service=_ForcedLLM("Class `pkg.app.BaseService` is defined in `pkg/app.py`."),
    )
    env_sub.reset(case_index=0, risk_lambda=1.0)
    _, _, done_s, _, info_s = env_sub.step(RLAction.ANSWER)
    assert done_s is True
    assert info_s["generation_outcome"] == GenerationOutcome.SUBSTANTIVE_ANSWER.value
    assert info_s["claim_count"] == 1


def test_action_executor_verify_records_generation_outcome(ci_benchmark_workspace) -> None:
    cases, indexes, _, _ = ci_benchmark_workspace
    repo_id = cases[0].repository_id
    idx = indexes[repo_id]
    executor = ActionExecutor(
        repository_id=repo_id,
        index=idx,
        retriever=Retriever(idx),
        llm_service=LLMService(mock_mode=True),
    )
    res = executor.execute_verify("ABSTAIN Not enough evidence.")
    assert res.success is True
    assert res.metadata["generation_outcome"] == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert res.metadata["claim_count"] == 0

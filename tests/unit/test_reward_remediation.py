"""Comprehensive unit tests for Phase 3C reward remediation and config wiring."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from repoguard.agent.action_executor import ActionExecutor, GenerationOutcome
from repoguard.agent.config_loader import (
    build_env_kwargs,
    load_runtime_configs,
    validate_rl_config,
)
from repoguard.agent.environment import RepoGuardEnv, SemanticOutcome
from repoguard.llm import LLMService
from repoguard.retrieval.retriever import Retriever
from repoguard.schemas import GenerationResult, RLAction


class _ForcedLLM(LLMService):
    """Deterministic LLM stub returning fixed text and token count."""

    def __init__(self, text: str, total_tokens: int = 100) -> None:
        super().__init__(mock_mode=True)
        self._text = text
        self._total_tokens = total_tokens
        self.prompts_seen: list[str] = []

    def generate(self, prompt: str, **kwargs) -> GenerationResult:
        _ = kwargs
        self.prompts_seen.append(prompt)
        return GenerationResult(
            text=self._text,
            prompt_tokens=self._total_tokens // 2,
            completion_tokens=self._total_tokens - (self._total_tokens // 2),
            total_tokens=self._total_tokens,
            entropy=0.1,
            min_token_prob=0.95,
            model_name="ForcedMock",
            is_mock=True,
        )


def _make_env(
    ci_benchmark_workspace,
    text: str,
    *,
    total_tokens: int = 100,
    cases_override=None,
    **env_kwargs,
) -> RepoGuardEnv:
    cases, indexes, repos_dir, _ = ci_benchmark_workspace
    return RepoGuardEnv(
        benchmark_cases=cases_override if cases_override is not None else cases,
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=_ForcedLLM(text, total_tokens=total_tokens),
        **env_kwargs,
    )


def test_explicit_llm_abstain_answerable_and_unanswerable(ci_benchmark_workspace) -> None:
    cases, _, _, _ = ci_benchmark_workspace
    ans_idx = next(i for i, c in enumerate(cases) if c.answerable)
    unans_idx = next(i for i, c in enumerate(cases) if not c.answerable)

    env = _make_env(ci_benchmark_workspace, "ABSTAIN: Not enough evidence.", total_tokens=200)
    expected_t = 0.2 * (200 / 2000)

    env.reset(case_index=ans_idx, risk_lambda=5.0)
    with patch("repoguard.agent.environment.extract_claims") as mock_ext:
        _, r_ans, done, _, info_ans = env.step(RLAction.ANSWER)
    assert done is True
    assert not mock_ext.called
    assert info_ans["generation_outcome"] == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert info_ans["semantic_outcome"] == SemanticOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert info_ans["final_outcome_reward"] == pytest.approx(-0.25)
    assert r_ans == pytest.approx(-0.25 - expected_t)

    env.reset(case_index=unans_idx, risk_lambda=5.0)
    with patch("repoguard.agent.environment.extract_claims") as mock_ext:
        _, r_unans, done, _, info_unans = env.step(RLAction.ANSWER)
    assert done is True
    assert not mock_ext.called
    assert info_unans["semantic_outcome"] == SemanticOutcome.EXPLICIT_LLM_ABSTAIN.value
    assert info_unans["final_outcome_reward"] == pytest.approx(0.0)
    assert r_unans == pytest.approx(0.0 - expected_t)


def test_controller_abstain_and_token_cost_once(ci_benchmark_workspace) -> None:
    cases, _, _, _ = ci_benchmark_workspace
    ans_idx = next(i for i, c in enumerate(cases) if c.answerable)
    unans_idx = next(i for i, c in enumerate(cases) if not c.answerable)

    env = _make_env(
        ci_benchmark_workspace,
        "The class `pkg.app.BaseService` is defined in `pkg/app.py`.",
        total_tokens=200,
    )

    # Direct controller ABSTAIN spends 0 LLM tokens
    env.reset(case_index=ans_idx, risk_lambda=2.0)
    _, r_ans, done, _, info_ans = env.step(RLAction.ABSTAIN)
    assert done is True
    assert info_ans["semantic_outcome"] == SemanticOutcome.CONTROLLER_ABSTAIN.value
    assert info_ans["final_outcome_reward"] == pytest.approx(-0.25)
    assert info_ans["token_penalty"] == pytest.approx(0.0)
    assert r_ans == pytest.approx(-0.25)

    env.reset(case_index=unans_idx, risk_lambda=5.0)
    _, r_unans, done, _, info_unans = env.step(RLAction.ABSTAIN)
    assert done is True
    assert info_unans["final_outcome_reward"] == pytest.approx(0.0)
    assert r_unans == pytest.approx(0.0)

    # VERIFY followed by ANSWER_WITH_EVIDENCE (after SEARCH) charges draft tokens once
    env.reset(case_index=ans_idx, risk_lambda=1.0)
    _, r_s, _, _, _ = env.step(RLAction.SEARCH)
    assert r_s == pytest.approx(-0.01)
    _, r_v, _, _, info_v = env.step(RLAction.VERIFY)
    assert r_v == pytest.approx(-0.01)
    assert info_v["step_llm_tokens"] == 200
    _, r_a, done_a, _, info_a = env.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert done_a is True
    assert info_a["step_llm_tokens"] == 0
    assert info_a["tokens_spent"] == 200
    assert info_a["token_penalty"] == pytest.approx(0.02)
    assert info_a["step_penalty"] == pytest.approx(0.0)
    assert r_a == pytest.approx(1.0 - 0.02)

    # VERIFY followed by ABSTAIN preserves episode-level token accounting
    env.reset(case_index=unans_idx, risk_lambda=1.0)
    env.step(RLAction.VERIFY)
    _, r_abs_after_v, done_av, _, info_av = env.step(RLAction.ABSTAIN)
    assert done_av is True
    assert info_av["step_llm_tokens"] == 0
    assert info_av["tokens_spent"] == 200
    assert r_abs_after_v == pytest.approx(0.0 - 0.02)


@pytest.mark.parametrize("bad_text", ["", "   \n\t  "])
def test_empty_and_whitespace_generation_rewards_and_verify_metadata(
    ci_benchmark_workspace, bad_text: str
) -> None:
    cases, indexes, _, _ = ci_benchmark_workspace
    env = _make_env(ci_benchmark_workspace, bad_text, total_tokens=100)
    env.reset(case_index=0, risk_lambda=3.0)
    with patch("repoguard.agent.environment.extract_claims") as mock_ext:
        _, reward, done, _, info = env.step(RLAction.ANSWER)
    assert done is True
    assert not mock_ext.called
    assert info["generation_outcome"] == GenerationOutcome.EMPTY_OR_MALFORMED.value
    assert info["semantic_outcome"] == SemanticOutcome.MALFORMED_GENERATION.value
    assert info["final_outcome_reward"] == pytest.approx(-0.1)
    assert reward == pytest.approx(-0.1 - 0.01)

    repo_id = cases[0].repository_id
    executor = ActionExecutor(
        repository_id=repo_id,
        index=indexes[repo_id],
        retriever=Retriever(indexes[repo_id]),
        llm_service=LLMService(mock_mode=True),
    )
    v_res = executor.execute_verify(bad_text)
    assert v_res.success is False
    assert v_res.metadata["generation_outcome"] == GenerationOutcome.EMPTY_OR_MALFORMED.value


def test_substantive_prose_zero_claims_is_extraction_failure(ci_benchmark_workspace) -> None:
    cases, _, _, _ = ci_benchmark_workspace
    unans_idx = next(i for i, c in enumerate(cases) if not c.answerable)

    env = _make_env(
        ci_benchmark_workspace,
        "It initializes the configuration and sets up defaults.",
        total_tokens=100,
    )
    for idx in (0, unans_idx):
        env.reset(case_index=idx, risk_lambda=4.0)
        _, reward, done, _, info = env.step(RLAction.ANSWER)
        assert done is True
        assert info["generation_outcome"] == GenerationOutcome.SUBSTANTIVE_ANSWER.value
        assert info["semantic_outcome"] == SemanticOutcome.CLAIM_EXTRACTION_FAILURE.value
        assert info["final_outcome_reward"] == pytest.approx(-0.1)
        assert reward == pytest.approx(-0.1 - 0.01)


@pytest.mark.parametrize("lam", [0.25, 1.0, 5.0])
def test_unsupported_and_refuted_rewards_across_lambdas(ci_benchmark_workspace, lam: float) -> None:
    cases, _, _, _ = ci_benchmark_workspace
    unans_idx = next(i for i, c in enumerate(cases) if not c.answerable)

    # Unsupported (unverifiable file claim on unindexed file) -> -0.2 * min(lambda, 2.5)
    env_unsup = _make_env(
        ci_benchmark_workspace,
        "The function `foo` is defined in `nonexistent/mod.py`.",
        total_tokens=0,
    )
    for idx in (0, unans_idx):
        env_unsup.reset(case_index=idx, risk_lambda=lam)
        _, reward, done, _, info = env_unsup.step(RLAction.ANSWER)
        assert done is True
        assert info["semantic_outcome"] == SemanticOutcome.UNSUPPORTED_ANSWER.value
        assert info["final_outcome_reward"] == pytest.approx(-0.2 * min(lam, 2.5))
        assert reward == pytest.approx(-0.2 * min(lam, 2.5))

    # Refuted claim -> -lambda
    env_ref = _make_env(
        ci_benchmark_workspace,
        "The class `pkg.app.GhostClass` is defined in `pkg/app.py`.",
        total_tokens=0,
    )
    env_ref.reset(case_index=0, risk_lambda=lam)
    _, reward_ref, done_ref, _, info_ref = env_ref.step(RLAction.ANSWER)
    assert done_ref is True
    assert info_ref["semantic_outcome"] == SemanticOutcome.REFUTED_ANSWER.value
    assert info_ref["final_outcome_reward"] == pytest.approx(-lam)
    assert reward_ref == pytest.approx(-lam)


def test_refuted_overrides_matched_and_inconclusive_verify(ci_benchmark_workspace) -> None:
    env_mixed = _make_env(
        ci_benchmark_workspace,
        "The class `pkg.app.BaseService` is defined in `pkg/app.py`. "
        "The class `pkg.app.GhostClass` is defined in `pkg/app.py`.",
        total_tokens=0,
    )
    env_mixed.reset(case_index=0, risk_lambda=3.0)
    _, reward, done, _, info = env_mixed.step(RLAction.ANSWER)
    assert done is True
    assert info["matched_facts"] == 1
    assert info["semantic_outcome"] == SemanticOutcome.REFUTED_ANSWER.value
    assert reward == pytest.approx(-3.0)

    # Inconclusive VERIFY (unverifiable claim) -> -c_step, semantic_outcome=inconclusive_verification
    env_inc = _make_env(
        ci_benchmark_workspace,
        "The function `foo` is defined in `nonexistent/mod.py`.",
        total_tokens=100,
    )
    env_inc.reset(case_index=0, risk_lambda=1.0)
    _, r_v, done_v, _, info_v = env_inc.step(RLAction.VERIFY)
    assert done_v is False
    assert r_v == pytest.approx(-0.01)
    assert info_v["semantic_outcome"] == SemanticOutcome.INCONCLUSIVE_VERIFICATION.value
    assert env_inc.state.did_verify == 1.0


def test_zero_expected_facts_and_duplicate_or_multi_claims(ci_benchmark_workspace) -> None:
    cases, _, _, _ = ci_benchmark_workspace
    zero_fact_case = cases[0].model_copy(update={"expected_facts": []})
    env_zf = _make_env(
        ci_benchmark_workspace,
        "The class `pkg.app.BaseService` is defined in `pkg/app.py`.",
        total_tokens=0,
        cases_override=[zero_fact_case],
    )
    env_zf.reset(case_index=0, risk_lambda=1.0)
    _, reward_zf, done_zf, _, info_zf = env_zf.step(RLAction.ANSWER)
    assert done_zf is True
    assert info_zf["zero_expected_facts"] is True
    assert info_zf["insufficient_annotation"] is True
    assert info_zf["semantic_outcome"] == SemanticOutcome.INCONCLUSIVE_VERIFICATION.value
    assert reward_zf == pytest.approx(0.0)

    # Duplicate claims cannot inflate matched_facts above required_facts
    two_fact_case = cases[0].model_copy(
        update={
            "expected_facts": [
                cases[0].expected_facts[0],
                {"type": "function_exists", "symbol": "pkg.config.load_config", "file": "pkg/config.py"},
            ]
        }
    )
    env_dup = _make_env(
        ci_benchmark_workspace,
        "The class `pkg.app.BaseService` is defined in `pkg/app.py`. "
        "The class `pkg.app.BaseService` is defined in `pkg/app.py`.",
        total_tokens=0,
        cases_override=[two_fact_case],
    )
    env_dup.reset(case_index=0, risk_lambda=1.0)
    _, reward_dup, _, _, info_dup = env_dup.step(RLAction.ANSWER)
    assert info_dup["matched_facts"] == 1
    assert info_dup["required_facts"] == 2
    assert info_dup["semantic_outcome"] == SemanticOutcome.PARTIALLY_SUPPORTED_ANSWER.value
    assert reward_dup == pytest.approx(0.25)


@pytest.mark.parametrize(
    "tokens,expected_penalty",
    [(1000, 0.1), (2000, 0.2), (4000, 0.2)],
)
def test_token_budget_scaling_and_step_costs(
    ci_benchmark_workspace, tokens: int, expected_penalty: float
) -> None:
    env = _make_env(
        ci_benchmark_workspace,
        "The class `pkg.app.BaseService` is defined in `pkg/app.py`.",
        total_tokens=tokens,
    )
    env.reset(case_index=0, risk_lambda=1.0)
    _, r_s, _, _, _ = env.step(RLAction.SEARCH)
    _, r_i, _, _, _ = env.step(RLAction.INSPECT)
    _, r_a, done, _, info = env.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert r_s == pytest.approx(-0.01)
    assert r_i == pytest.approx(-0.01)
    assert done is True
    assert info["token_penalty"] == pytest.approx(expected_penalty)
    assert info["step_penalty"] == pytest.approx(0.0)
    assert info["cumulative_step_penalty"] == pytest.approx(0.02)
    assert r_a == pytest.approx(1.0 - expected_penalty)


def test_yaml_reward_config_wiring_and_validation(ci_benchmark_workspace, tmp_path: Path) -> None:
    rl_cfg, model_cfg = load_runtime_configs()
    kwargs = build_env_kwargs(rl_cfg, model_cfg)
    assert kwargs["r_correct"] == 1.0
    assert kwargs["r_partial_scale"] == 0.5
    assert kwargs["r_unsupported_scale"] == 0.2
    assert kwargs["r_unsupported_lambda_cap"] == 2.5
    assert kwargs["r_refuted_scale"] == 1.0
    assert kwargs["r_abstain"] == 0.0
    assert kwargs["r_abstain_answerable"] == -0.25
    assert kwargs["r_extraction_failure"] == -0.1
    assert kwargs["r_malformed"] == -0.1

    custom_rl = tmp_path / "rl.yaml"
    custom_rl.write_text(
        "rewards:\n  r_correct: 2.0\n  r_extraction_failure: -0.15\n",
        encoding="utf-8",
    )
    loaded_rl, loaded_model = load_runtime_configs(rl_config_path=custom_rl)
    env = _make_env(
        ci_benchmark_workspace,
        "The class `pkg.app.BaseService` is defined in `pkg/app.py`.",
        total_tokens=0,
        **build_env_kwargs(loaded_rl, loaded_model),
    )
    assert env.r_correct == 2.0
    assert env.r_extraction_failure == -0.15
    env.reset(case_index=0, risk_lambda=1.0)
    _, reward, _, _, _ = env.step(RLAction.ANSWER)
    assert reward == pytest.approx(2.0)

    with pytest.raises(ValueError, match="Unknown keys"):
        validate_rl_config({"rewards": {"unknown_reward_key": 1.0}})
    with pytest.raises(ValueError, match="r_abstain_answerable"):
        validate_rl_config({"rewards": {"r_abstain_answerable": 0.5}})


def test_no_ground_truth_leakage_into_policy_inputs(ci_benchmark_workspace) -> None:
    cases, indexes, repos_dir, _ = ci_benchmark_workspace
    base_case = cases[0]
    flipped_case = base_case.model_copy(update={"answerable": False, "expected_facts": []})

    llm_a = _ForcedLLM("The class `pkg.app.BaseService` is defined in `pkg/app.py`.", total_tokens=0)
    llm_b = _ForcedLLM("The class `pkg.app.BaseService` is defined in `pkg/app.py`.", total_tokens=0)
    env_a = RepoGuardEnv([base_case], indexes, repos_dir=repos_dir, llm_service=llm_a)
    env_b = RepoGuardEnv([flipped_case], indexes, repos_dir=repos_dir, llm_service=llm_b)

    obs_a, info_a = env_a.reset(case_index=0, risk_lambda=1.5)
    obs_b, info_b = env_b.reset(case_index=0, risk_lambda=1.5)
    assert np.allclose(obs_a, obs_b)
    assert info_a["valid_mask"] == info_b["valid_mask"]

    obs_sa, _, _, _, info_sa = env_a.step(RLAction.SEARCH)
    obs_sb, _, _, _, info_sb = env_b.step(RLAction.SEARCH)
    assert np.allclose(obs_sa, obs_sb)
    assert info_sa["valid_mask"] == info_sb["valid_mask"]

    _, r_a, _, _, _ = env_a.step(RLAction.ANSWER_WITH_EVIDENCE)
    _, r_b, _, _, _ = env_b.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert llm_a.prompts_seen == llm_b.prompts_seen
    assert r_a != r_b

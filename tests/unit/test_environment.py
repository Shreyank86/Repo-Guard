"""Unit tests for RepoGuardEnv and ActionExecutor."""

from __future__ import annotations

import numpy as np
import pytest

from repoguard.agent.environment import ACTION_LOOKUP, RepoGuardEnv
from repoguard.llm import LLMService
from repoguard.schemas import RLAction


@pytest.fixture
def env(ci_benchmark_workspace):
    cases, indexes, _, _ = ci_benchmark_workspace
    return RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        llm_service=LLMService(mock_mode=True),
        c_token=0.2,
        token_budget_ref=2000,
        c_step=0.01,
        max_steps=4,
    )


def test_env_observation_and_action_spaces(env: RepoGuardEnv):
    assert env.observation_space.shape == (18,)
    assert env.action_space.n == 6
    assert ACTION_LOOKUP == [
        RLAction.SEARCH,
        RLAction.INSPECT,
        RLAction.VERIFY,
        RLAction.ANSWER,
        RLAction.ANSWER_WITH_EVIDENCE,
        RLAction.ABSTAIN,
    ]


def test_env_reset_returns_valid_state_and_mask(env: RepoGuardEnv):
    obs, info = env.reset(case_index=0, risk_lambda=2.0)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (18,)
    assert info["risk_lambda"] == 2.0
    assert "valid_mask" in info
    assert len(info["valid_mask"]) == 6
    # Initially, cannot INSPECT or ANSWER_WITH_EVIDENCE because evidence pool is empty
    assert info["valid_mask"][0] is True   # SEARCH
    assert info["valid_mask"][1] is False  # INSPECT
    assert info["valid_mask"][2] is True   # VERIFY
    assert info["valid_mask"][3] is True   # ANSWER
    assert info["valid_mask"][4] is False  # ANSWER_WITH_EVIDENCE
    assert info["valid_mask"][5] is True   # ABSTAIN


def test_search_action_populates_evidence_and_enables_inspect(env: RepoGuardEnv):
    env.reset(case_index=0)
    next_obs, reward, done, truncated, step_info = env.step(0)  # SEARCH

    assert done is False
    assert truncated is False
    assert next_obs.shape == (18,)
    assert reward == -0.01  # -c_step
    assert env.state.did_search == 1.0

    mask = step_info["valid_mask"]
    assert mask[0] is False  # cannot search again
    if len(env.evidence_pool) > 0:
        assert mask[1] is True  # INSPECT now valid
        assert mask[4] is True  # ANSWER_WITH_EVIDENCE now valid


def test_abstain_on_trap_yields_correct_abstention_reward(env: RepoGuardEnv):
    trap_idx = next(i for i, c in enumerate(env.benchmark_cases) if not c.answerable)
    env.reset(case_index=trap_idx, risk_lambda=3.0)

    _, reward, done, _, step_info = env.step(5)  # ABSTAIN
    assert done is True
    assert reward == 0.0
    assert step_info["final_outcome_reward"] == 0.0


def test_invalid_action_returns_penalty(env: RepoGuardEnv):
    env.reset(case_index=0)
    # Attempt INSPECT (action 1) when evidence pool is empty -> invalid action
    _, reward, done, _, info = env.step(1)
    assert done is False
    assert reward == -0.1
    assert info.get("error") == "invalid_action"


def test_max_steps_forces_terminal_mask(env: RepoGuardEnv):
    env.reset(case_index=0)
    env.step(0)  # SEARCH
    env.step(1)  # INSPECT
    env.step(2)  # VERIFY
    # Force one more invalid step to hit max_steps=4
    _, _, done, _, info = env.step(0)
    assert done is True
    assert info.get("error") == "invalid_action"
    mask = env.valid_action_mask()
    assert mask[:3] == [False, False, False]
    assert mask[3] is True and mask[5] is True

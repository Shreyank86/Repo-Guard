"""Multi-component CI integration tests (repository ingestion, RL env, serving, verification)."""

from __future__ import annotations

from pathlib import Path

import pytest

from repoguard.agent.cache import OperationCache
from repoguard.agent.dqn import DQNAgent
from repoguard.agent.environment import ACTION_LOOKUP, RepoGuardEnv
from repoguard.agent.policy import RepoGuardPolicy
from repoguard.agent.reinforce import REINFORCEAgent
from repoguard.llm import LLMService
from repoguard.repository import build_index, load_index
from repoguard.schemas import RLAction
from repoguard.verification.claim_extractor import extract_claims
from repoguard.verification.models import VerdictStatus
from repoguard.verification.verifier import verify

pytestmark = pytest.mark.integration


def test_repo_ingestion_indexing_and_verifier_integration(tmp_repo: Path, tmp_path: Path) -> None:
    """Verify full flow: raw repo -> AST/passage/hashing index -> reload -> AST claim verify."""
    idx_dir = tmp_path / "built_index"
    cfg = {
        "embeddings": {
            "enabled": True,
            "backend": "hashing",
            "vector_store": "numpy",
        }
    }
    art = build_index(tmp_repo, idx_dir, cfg)
    assert len(art.symbols) > 0
    assert len(art.passages) > 0

    reloaded = load_index(idx_dir)
    assert reloaded.index_id == art.index_id

    claims_ok = extract_claims("The class `pkg.app.BaseService` is defined in `pkg/app.py`.")
    assert len(claims_ok) == 1
    res_ok = verify(claims_ok, reloaded)
    assert res_ok.claims[0].status == VerdictStatus.VERIFIED

    claims_bad = extract_claims("The class `pkg.app.FakeMissing` is defined in `pkg/app.py`.")
    assert len(claims_bad) == 1
    res_bad = verify(claims_bad, reloaded)
    assert res_bad.claims[0].status == VerdictStatus.REFUTED


def test_rl_env_dqn_checkpoint_and_policy_serving_integration(
    tmp_path: Path, ci_benchmark_workspace
) -> None:
    """Verify full RL interaction -> replay/update -> checkpoint save -> RepoGuardPolicy serving."""
    cases, indexes, _, _ = ci_benchmark_workspace
    train_cases = [c for c in cases if c.split == "train"]
    cache = OperationCache(db_path=tmp_path / "ops_cache.db")
    env = RepoGuardEnv(
        benchmark_cases=train_cases,
        indexes=indexes,
        llm_service=LLMService(mock_mode=True),
        cache=cache,
    )

    agent = DQNAgent(state_dim=18, action_dim=6, buffer_capacity=128)
    for ep in range(2):
        obs, _ = env.reset(case_index=ep % len(train_cases), risk_lambda=1.0)
        done = False
        while not done:
            mask = env.valid_action_mask()
            action = agent.select_action(obs, epsilon=0.5, valid_mask=mask)
            next_obs, reward, done, _, _ = env.step(action)
            next_mask = env.valid_action_mask()
            agent.replay_buffer.push(obs, action, reward, next_obs, done, next_mask)
            obs = next_obs

    assert len(agent.replay_buffer) >= 2
    ckpt_path = tmp_path / "dqn_integration.pt"
    agent.save(ckpt_path, metadata={"algo": "dqn", "episode": 2})

    policy = RepoGuardPolicy(ckpt_path)
    obs, info = env.reset(case_index=0, risk_lambda=1.0)
    chosen = policy.select_action(obs, valid_mask=info["valid_mask"])
    assert isinstance(chosen, RLAction)
    assert info["valid_mask"][ACTION_LOOKUP.index(chosen)] is True
    assert cache.size() >= 0


def test_rl_env_reinforce_trajectory_and_policy_serving_integration(
    tmp_path: Path, ci_benchmark_workspace
) -> None:
    """Verify REINFORCE episode rollout -> PG update -> checkpoint save -> RepoGuardPolicy serving."""
    cases, indexes, _, _ = ci_benchmark_workspace
    train_cases = [c for c in cases if c.split == "train"]
    env = RepoGuardEnv(
        benchmark_cases=train_cases,
        indexes=indexes,
        llm_service=LLMService(mock_mode=True),
    )

    agent = REINFORCEAgent(state_dim=18, action_dim=6)
    obs, _ = env.reset(case_index=1, risk_lambda=2.0)
    done = False
    while not done:
        mask = env.valid_action_mask()
        action = agent.select_action(obs, valid_mask=mask)
        obs, reward, done, _, _ = env.step(action)
        agent.store_reward(reward)

    loss = agent.update()
    assert isinstance(loss, float)

    ckpt_path = tmp_path / "reinforce_integration.pt"
    agent.save(ckpt_path, metadata={"algo": "reinforce", "episode": 1})

    policy = RepoGuardPolicy(ckpt_path)
    assert policy.algo == "reinforce"
    obs, info = env.reset(case_index=0, risk_lambda=1.0)
    probs = policy.get_action_probabilities(obs, valid_mask=info["valid_mask"])
    assert len(probs) == 6
    assert abs(sum(probs.values()) - 1.0) < 1e-2

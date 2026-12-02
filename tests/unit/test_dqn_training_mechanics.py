"""Regression tests for DQN epsilon lifecycle, target-network sync, and offline training smoke."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from repoguard.agent.dqn import DQNAgent
from repoguard.agent.policy import RepoGuardPolicy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def test_epsilon_greedy_and_masking_behaviour():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)

    agent = DQNAgent(state_dim=18, action_dim=6, device="cpu")
    state = np.zeros(18, dtype=np.float32)
    mask = [True, False, True, True, False, True]

    # Greedy (epsilon=0.0)
    act_g, info_g = agent.select_action_with_info(state, epsilon=0.0, valid_mask=mask)
    assert info_g["epsilon"] == 0.0
    assert info_g["is_greedy"] is True
    assert info_g["is_exploratory"] is False
    assert mask[act_g] is True

    # Exploratory (epsilon=1.0)
    for _ in range(10):
        act_e, info_e = agent.select_action_with_info(state, epsilon=1.0, valid_mask=mask)
        assert info_e["epsilon"] == 1.0
        assert info_e["is_exploratory"] is True
        assert info_e["is_greedy"] is False
        assert mask[act_e] is True


def test_target_network_sync_interval_and_checkpoint_preservation(tmp_path: Path):
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)

    agent = DQNAgent(
        state_dim=18,
        action_dim=6,
        buffer_capacity=100,
        target_update_interval=2,
        device="cpu",
    )
    assert agent.policy_target_param_diff() == pytest.approx(0.0, abs=1e-7)
    assert agent.target_sync_count == 0

    s = np.ones(18, dtype=np.float32) * 0.5
    ns = np.ones(18, dtype=np.float32) * 0.25
    mask = [True] * 6
    for i in range(10):
        agent.replay_buffer.push(s, i % 6, 1.0, ns, i % 2 == 0, mask)

    # Update 1: policy_net changes, target_net does NOT sync yet
    loss1 = agent.update(batch_size=4)
    assert loss1 is not None
    assert agent.update_count == 1
    assert agent.target_sync_count == 0
    assert agent.policy_target_param_diff() > 0.0

    # Update 2: hits target_update_interval=2 -> target_net syncs
    loss2 = agent.update(batch_size=4)
    assert loss2 is not None
    assert agent.update_count == 2
    assert agent.target_sync_count == 1
    assert agent.last_target_sync_update == 2
    assert agent.policy_target_param_diff() == pytest.approx(0.0, abs=1e-6)

    # Save and reload preserves both networks and counters
    ckpt = tmp_path / "dqn_sync.pt"
    agent.save(ckpt, metadata={"epsilon": 0.42, "episode": 5})
    reloaded = DQNAgent(state_dim=18, action_dim=6, device="cpu")
    meta = reloaded.load(ckpt, restore_rng=True)
    assert meta["epsilon"] == 0.42
    assert reloaded.update_count == 2
    assert reloaded.target_sync_count == 1
    assert reloaded.last_target_sync_update == 2
    assert reloaded.target_update_interval == 2
    assert reloaded.policy_target_param_diff() == pytest.approx(0.0, abs=1e-6)

    # Evaluation via RepoGuardPolicy does not modify target_net
    pol = RepoGuardPolicy(ckpt, device="cpu")
    _ = pol.select_action(s, valid_mask=mask)
    assert reloaded.policy_target_param_diff() == pytest.approx(0.0, abs=1e-6)


def test_offline_pilot_training_smoke_epsilon_decay_and_resume(ci_benchmark_workspace, tmp_path: Path):
    import run_pilot_20  # noqa: E402

    cases, _indexes, _benchmark_path, indexes_dir = ci_benchmark_workspace
    repos_dir = tmp_path / "repos"
    repos_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_path / "mini_manifest.jsonl"
    manifest_path.write_text("\n".join(c.model_dump_json() for c in cases) + "\n", encoding="utf-8")

    out_dir = tmp_path / "pilot_out"
    ckpt_dir = tmp_path / "pilot_ckpts"
    cache_db = tmp_path / "cache.db"

    # Stage A
    res_a = run_pilot_20.run_pilot([
        "--manifest", str(manifest_path),
        "--indexes", str(indexes_dir),
        "--repos-dir", str(repos_dir),
        "--stage", "stage_a",
        "--run-id", "smoke_dqn",
        "--output-dir", str(out_dir),
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--mock",
    ])
    assert res_a["status"] == "completed"

    # Stage B (interrupted after 3 episodes, then resumed)
    res_b1 = run_pilot_20.run_pilot([
        "--manifest", str(manifest_path),
        "--indexes", str(indexes_dir),
        "--repos-dir", str(repos_dir),
        "--stage", "stage_b",
        "--run-id", "smoke_dqn",
        "--resume",
        "--interrupt-after", "3",
        "--output-dir", str(out_dir),
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--mock",
    ])
    assert res_b1["status"] == "interrupted"

    res_b2 = run_pilot_20.run_pilot([
        "--manifest", str(manifest_path),
        "--indexes", str(indexes_dir),
        "--repos-dir", str(repos_dir),
        "--stage", "stage_b",
        "--run-id", "smoke_dqn",
        "--resume",
        "--output-dir", str(out_dir),
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--mock",
    ])
    assert res_b2["status"] == "completed"

    # Stage C
    res_c = run_pilot_20.run_pilot([
        "--manifest", str(manifest_path),
        "--indexes", str(indexes_dir),
        "--repos-dir", str(repos_dir),
        "--stage", "stage_c",
        "--run-id", "smoke_dqn",
        "--resume",
        "--output-dir", str(out_dir),
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--mock",
    ])
    assert res_c["status"] == "completed"

    step_rows = [
        json.loads(line)
        for line in (out_dir / "traces/step_traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stage_a_steps = [r for r in step_rows if r["stage"] == "stage_a"]
    stage_b_steps = [r for r in step_rows if r["stage"] == "stage_b"]
    stage_c_steps = [r for r in step_rows if r["stage"] == "stage_c"]

    # Stage A and Stage C must be purely greedy (epsilon == 0.0)
    assert all(r["epsilon"] == 0.0 and r["is_greedy"] is True for r in stage_a_steps)
    assert all(r["epsilon"] == 0.0 and r["is_greedy"] is True for r in stage_c_steps)

    # Stage B epsilon must actually decay across episodes (not stuck at 1.0)
    b_epsilons = [r["epsilon"] for r in stage_b_steps]
    assert b_epsilons[0] == pytest.approx(1.0, abs=1e-6)
    assert min(b_epsilons) < 1.0

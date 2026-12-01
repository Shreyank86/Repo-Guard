"""Unit and offline integration tests for MLflow experiment tracking in RepoGuard."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from repoguard.agent.mlflow_tracker import (
    DEFAULT_MLFLOW_URI,
    MLflowTrainingTracker,
    build_run_name,
    get_experiment_name,
)

ROOT = Path(__file__).resolve().parents[2]


def test_experiment_mapping_and_run_names() -> None:
    assert get_experiment_name("dqn") == "RepoGuard_DQN"
    assert get_experiment_name("DQN") == "RepoGuard_DQN"
    assert get_experiment_name("reinforce") == "RepoGuard_REINFORCE"
    with pytest.raises(ValueError):
        get_experiment_name("unknown_algo")

    fresh_name = build_run_name("dqn", seed=42, resumed=False, timestamp="20261201_000000")
    assert fresh_name == "dqn_seed42_20261201_000000"

    resumed_name = build_run_name(
        "reinforce", seed=7, resumed=True, start_episode=51, timestamp="20261201_000000"
    )
    assert resumed_name == "reinforce_seed7_resume_ep51_20261201_000000"


def test_unreachable_mlflow_server_fails_clearly() -> None:
    """Ensure unavailability raises ConnectionError rather than silently succeeding."""
    tracker = MLflowTrainingTracker(enabled=True, tracking_uri="http://127.0.0.1:59999")
    with pytest.raises(ConnectionError, match="Cannot connect to MLflow tracking server"):
        tracker.start(algo="dqn", seed=42, split="train", mock_mode=True)


def test_loss_omitted_until_update_occurs_and_resume_preserves_steps(tmp_path: Path) -> None:
    """Verify loss omission when loss=None, param filtering, tags, artifacts, and run completion."""
    db_path = (tmp_path / "test_mlflow.db").as_posix()
    tracking_uri = f"sqlite:///{db_path}"
    artifact_loc = (tmp_path / "mlartifacts").as_uri()
    client = MlflowClient(tracking_uri=tracking_uri)
    client.create_experiment("RepoGuard_DQN", artifact_location=artifact_loc)

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / "dqn_checkpoint_ep2.pt"
    latest_file = ckpt_dir / "dqn_policy_latest.pt"
    hist_file = ckpt_dir / "dqn_training_history.json"
    ckpt_file.write_bytes(b"ckpt")
    latest_file.write_bytes(b"latest")
    hist_file.write_text('[{"episode": 1, "reward": -0.2}]', encoding="utf-8")

    tracker = MLflowTrainingTracker(enabled=True, tracking_uri=tracking_uri)
    run_id = tracker.start(
        algo="dqn",
        seed=42,
        split="train",
        mock_mode=True,
        resumed=False,
        start_episode=1,
        params={
            "algorithm": "DQN",
            "seed": 42,
            "null_param": None,
        },
        config_snapshot={"seed": 42},
    )
    assert run_id is not None

    # Episode 1: replay buffer too small -> loss=None (must omit episode_loss / dqn_update_loss)
    tracker.log_episode(
        algo="dqn",
        episode=1,
        reward=-0.25,
        steps=1,
        risk_lambda=1.0,
        running_mean_reward=-0.25,
        running_mean_steps=1.0,
        loss=None,
        epsilon=0.995,
        replay_buffer_size=1,
    )
    # Episode 2: actual update occurred -> loss=0.123
    tracker.log_episode(
        algo="dqn",
        episode=2,
        reward=0.95,
        steps=3,
        risk_lambda=0.5,
        running_mean_reward=0.35,
        running_mean_steps=2.0,
        loss=0.123,
        epsilon=0.990,
        replay_buffer_size=32,
    )
    tracker.log_checkpoints(2, ckpt_path=ckpt_file, latest_path=latest_file, history_path=hist_file)
    tracker.finalize(
        status="completed",
        duration_sec=1.5,
        run_rewards=[-0.25, 0.95],
        run_steps=[1, 3],
        failed_episodes=[{"episode": 99, "error_type": "ValueError", "error": "sample"}],
        algo="dqn",
        final_epsilon=0.990,
    )

    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert "null_param" not in run.data.params
    assert run.data.params["algorithm"] == "DQN"
    assert run.data.tags["project"] == "RepoGuard"
    assert run.data.tags["training_status"] == "completed"
    assert run.data.tags["llm_mode"] == "mock"

    loss_history = client.get_metric_history(run_id, "episode_loss")
    assert [m.step for m in loss_history] == [2]
    assert loss_history[0].value == pytest.approx(0.123)

    reward_history = client.get_metric_history(run_id, "episode_reward")
    assert [m.step for m in reward_history] == [1, 2]

    top_artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert {"checkpoints", "training_history", "configuration", "diagnostics"}.issubset(
        top_artifacts
    )


@pytest.mark.integration
def test_end_to_end_train_agent_with_file_mlflow_and_resume(
    tmp_path: Path, ci_benchmark_workspace
) -> None:
    """Execute train_agent.py twice (fresh + resume) against an isolated sqlite:// MLflow URI."""
    _, _, bench_path, indexes_dir = ci_benchmark_workspace
    db_path = (tmp_path / "test_mlflow.db").as_posix()
    tracking_uri = f"sqlite:///{db_path}"
    artifact_loc = (tmp_path / "mlartifacts").as_uri()
    client = MlflowClient(tracking_uri=tracking_uri)
    client.create_experiment("RepoGuard_REINFORCE", artifact_location=artifact_loc)

    ckpt_dir = tmp_path / "reinforce_ckpts"
    cache_db = tmp_path / "operations.db"

    common = [
        sys.executable,
        str(ROOT / "scripts/train_agent.py"),
        "--algo", "reinforce",
        "--benchmark", str(bench_path),
        "--indexes", str(indexes_dir),
        "--episodes", "2",
        "--save-interval", "2",
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--seed", "42",
        "--mock",
        "--device", "cpu",
        "--mlflow-uri", tracking_uri,
    ]
    offline_env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    subprocess.run(common, env=offline_env, check=True)

    # Resume to episode 4
    resumed_cmd = [
        sys.executable,
        str(ROOT / "scripts/train_agent.py"),
        "--algo", "reinforce",
        "--benchmark", str(bench_path),
        "--indexes", str(indexes_dir),
        "--episodes", "4",
        "--save-interval", "2",
        "--auto-resume",
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--seed", "42",
        "--mock",
        "--device", "cpu",
        "--mlflow-uri", tracking_uri,
    ]
    subprocess.run(resumed_cmd, env=offline_env, check=True)

    exp = client.get_experiment_by_name("RepoGuard_REINFORCE")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id], order_by=["attribute.start_time ASC"])
    assert len(runs) == 2

    run1, run2 = runs[0], runs[1]
    assert run1.data.params["resumed"] == "False"
    assert run1.data.params["start_episode"] == "1"
    assert [m.step for m in client.get_metric_history(run1.info.run_id, "episode_reward")] == [1, 2]

    assert run2.data.params["resumed"] == "True"
    assert run2.data.params["start_episode"] == "3"
    assert "source_checkpoint" in run2.data.params
    assert [m.step for m in client.get_metric_history(run2.info.run_id, "episode_reward")] == [3, 4]
    assert run2.data.metrics["completed_episodes"] == 2.0
    assert "baseline_value" in run2.data.metrics
    assert "final_baseline" in run2.data.metrics
    assert DEFAULT_MLFLOW_URI == "http://127.0.0.1:5000"

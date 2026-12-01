"""Modular MLflow experiment tracking helper for RepoGuard RL training."""

from __future__ import annotations

import datetime as dt
import json
import logging
import tempfile
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger("train_agent.mlflow")

DEFAULT_MLFLOW_URI = "http://127.0.0.1:5000"

EXPERIMENT_MAP = {
    "dqn": "RepoGuard_DQN",
    "reinforce": "RepoGuard_REINFORCE",
}


def get_experiment_name(algo: str) -> str:
    """Return canonical MLflow experiment name for the given RL algorithm."""
    key = algo.lower()
    if key not in EXPERIMENT_MAP:
        raise ValueError(f"Unsupported algorithm for MLflow tracking: {algo!r}")
    return EXPERIMENT_MAP[key]


def build_run_name(
    algo: str,
    seed: int,
    resumed: bool = False,
    start_episode: int = 1,
    timestamp: str | None = None,
) -> str:
    """Generate a descriptive run name containing algorithm, seed, resume flag, and timestamp."""
    ts = timestamp or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{algo.lower()}_seed{seed}"
    if resumed:
        return f"{prefix}_resume_ep{start_episode}_{ts}"
    return f"{prefix}_{ts}"


def _filter_non_null(values: dict[str, Any]) -> dict[str, Any]:
    """Drop keys whose value is None so null parameters are never logged."""
    return {k: v for k, v in values.items() if v is not None}


class MLflowTrainingTracker:
    """Lifecycle manager for MLflow run initialization, metric logging, artifacts, and teardown."""

    def __init__(
        self,
        enabled: bool = True,
        tracking_uri: str = DEFAULT_MLFLOW_URI,
    ) -> None:
        self.enabled = enabled
        self.tracking_uri = tracking_uri
        self._mlflow: Any = None
        self.run_id: str | None = None
        self.experiment_name: str | None = None
        self._last_uploaded_ckpt: Path | None = None
        self._last_uploaded_latest: tuple[Path, int] | None = None
        self._last_uploaded_history: tuple[Path, int] | None = None
        self._finalized: bool = False

    def _verify_server_reachable(self) -> None:
        """Fail fast with an explicit error if an HTTP MLflow tracking server is unreachable."""
        if not self.tracking_uri.startswith(("http://", "https://")):
            return
        health_url = f"{self.tracking_uri.rstrip('/')}/health"
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status >= 400:
                    raise ConnectionError(
                        f"MLflow server at {self.tracking_uri} returned HTTP {resp.status}."
                    )
        except Exception as exc:
            raise ConnectionError(
                f"Cannot connect to MLflow tracking server at {self.tracking_uri}: {exc}. "
                "Ensure the MLflow server is running or pass --no-mlflow to disable tracking."
            ) from exc

    def start(
        self,
        algo: str,
        seed: int,
        split: str,
        mock_mode: bool,
        resumed: bool = False,
        start_episode: int = 1,
        params: dict[str, Any] | None = None,
        config_snapshot: dict[str, Any] | None = None,
    ) -> str | None:
        """Connect to MLflow, create the experiment run, and log initial params/tags/config."""
        if not self.enabled:
            return None

        try:
            import mlflow
        except ImportError as exc:
            raise RuntimeError(
                "MLflow tracking is enabled, but the 'mlflow' package is not installed. "
                "Install mlflow or pass --no-mlflow."
            ) from exc

        self._mlflow = mlflow
        self._verify_server_reachable()

        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            self.experiment_name = get_experiment_name(algo)
            mlflow.set_experiment(self.experiment_name)
            run_name = build_run_name(
                algo=algo,
                seed=seed,
                resumed=resumed,
                start_episode=start_episode,
            )
            run = mlflow.start_run(run_name=run_name)
            self.run_id = run.info.run_id

            mlflow.set_tags(
                {
                    "project": "RepoGuard",
                    "algorithm": algo.lower(),
                    "training_status": "running",
                    "training_split": split,
                    "llm_mode": "mock" if mock_mode else "live",
                    "resumed": "true" if resumed else "false",
                }
            )

            if params:
                clean_params = _filter_non_null(params)
                if clean_params:
                    mlflow.log_params(clean_params)

            if config_snapshot is not None:
                self._log_json_artifact(
                    config_snapshot,
                    filename="run_config.json",
                    artifact_path="configuration",
                )

            logger.info(
                "MLflow run started: experiment=%s, run_id=%s, uri=%s",
                self.experiment_name,
                self.run_id,
                self.tracking_uri,
            )
            return self.run_id
        except Exception as exc:
            self.close_on_error(exc)
            raise RuntimeError(f"Failed to initialize MLflow run at {self.tracking_uri}: {exc}") from exc

    def _log_json_artifact(self, payload: Any, filename: str, artifact_path: str) -> None:
        if not self.enabled or not self._mlflow or not self.run_id:
            return
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / filename
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self._mlflow.log_artifact(str(out_path), artifact_path=artifact_path)

    def log_episode(
        self,
        algo: str,
        episode: int,
        reward: float,
        steps: int,
        risk_lambda: float,
        running_mean_reward: float,
        running_mean_steps: float,
        loss: float | None,
        epsilon: float | None = None,
        replay_buffer_size: int | None = None,
        baseline: float | None = None,
    ) -> None:
        """Log per-episode metrics at step=episode, omitting loss if no update occurred."""
        if not self.enabled or not self._mlflow or not self.run_id:
            return

        metrics: dict[str, float] = {
            "episode_reward": float(reward),
            "episode_steps": float(steps),
            "risk_lambda": float(risk_lambda),
            "running_mean_reward": float(running_mean_reward),
            "running_mean_steps": float(running_mean_steps),
        }

        if loss is not None:
            metrics["episode_loss"] = float(loss)
            if algo.lower() == "dqn":
                metrics["dqn_update_loss"] = float(loss)
            elif algo.lower() == "reinforce":
                metrics["policy_gradient_loss"] = float(loss)

        if algo.lower() == "dqn":
            if epsilon is not None:
                metrics["epsilon"] = float(epsilon)
            if replay_buffer_size is not None:
                metrics["replay_buffer_size"] = float(replay_buffer_size)
        elif algo.lower() == "reinforce":
            if baseline is not None:
                metrics["baseline_value"] = float(baseline)

        self._mlflow.log_metrics(metrics, step=episode)

    def log_checkpoints(
        self,
        episode: int,
        ckpt_path: Path | None = None,
        latest_path: Path | None = None,
        history_path: Path | None = None,
    ) -> None:
        """Upload newly saved checkpoints and training history without redundant duplicates."""
        if not self.enabled or not self._mlflow or not self.run_id:
            return

        if ckpt_path and ckpt_path.exists() and self._last_uploaded_ckpt != ckpt_path:
            self._mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoints")
            self._last_uploaded_ckpt = ckpt_path

        if latest_path and latest_path.exists():
            tag = (latest_path, episode)
            if self._last_uploaded_latest != tag:
                self._mlflow.log_artifact(str(latest_path), artifact_path="checkpoints")
                self._last_uploaded_latest = tag

        if history_path and history_path.exists():
            tag = (history_path, episode)
            if self._last_uploaded_history != tag:
                self._mlflow.log_artifact(str(history_path), artifact_path="training_history")
                self._last_uploaded_history = tag

    def finalize(
        self,
        status: str,
        duration_sec: float,
        run_rewards: list[float],
        run_steps: list[int],
        failed_episodes: list[dict[str, Any]],
        algo: str,
        final_epsilon: float | None = None,
        final_baseline: float | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Log aggregate run metrics, failure diagnostics, and close the MLflow run."""
        if not self.enabled or not self._mlflow or self._finalized:
            return

        self._finalized = True
        mlflow_status = {
            "completed": "FINISHED",
            "interrupted": "KILLED",
            "failed": "FAILED",
        }.get(status, "FAILED")

        try:
            if self._mlflow.active_run() is not None:
                self._mlflow.set_tag("training_status", status)

                summary_metrics: dict[str, float] = {
                    "training_duration_sec": round(float(duration_sec), 3),
                    "completed_episodes": float(len(run_rewards)),
                    "failed_episodes": float(len(failed_episodes)),
                }
                if run_rewards:
                    summary_metrics["mean_reward"] = float(sum(run_rewards) / len(run_rewards))
                    summary_metrics["best_reward"] = float(max(run_rewards))
                    summary_metrics["worst_reward"] = float(min(run_rewards))
                if run_steps:
                    summary_metrics["mean_episode_steps"] = float(sum(run_steps) / len(run_steps))
                if algo.lower() == "dqn" and final_epsilon is not None:
                    summary_metrics["final_epsilon"] = float(final_epsilon)
                if algo.lower() == "reinforce" and final_baseline is not None:
                    summary_metrics["final_baseline"] = float(final_baseline)

                self._mlflow.log_metrics(summary_metrics)

                if failed_episodes:
                    self._log_json_artifact(
                        failed_episodes,
                        filename="failed_episodes.json",
                        artifact_path="diagnostics",
                    )

                if error is not None:
                    self._mlflow.set_tag("error_type", type(error).__name__)
                    self._log_json_artifact(
                        {
                            "error_type": type(error).__name__,
                            "error_message": str(error),
                            "traceback": traceback.format_exc(),
                        },
                        filename="fatal_error.json",
                        artifact_path="diagnostics",
                    )
        finally:
            if self._mlflow.active_run() is not None:
                self._mlflow.end_run(status=mlflow_status)

    def close_on_error(self, exc: BaseException) -> None:
        """Ensure an active MLflow run is marked FAILED and closed if startup fails."""
        if not self.enabled or not self._mlflow or self._finalized:
            return
        self._finalized = True
        try:
            if self._mlflow.active_run() is not None:
                self._mlflow.set_tag("training_status", "failed")
                self._mlflow.set_tag("error_type", type(exc).__name__)
                self._mlflow.end_run(status="FAILED")
        except Exception:
            pass

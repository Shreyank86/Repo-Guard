
import json
from pathlib import Path
import statistics
import mlflow

# Connect to MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HISTORY_DIR = PROJECT_ROOT / "artifacts" / "training_history"

experiments = {
    "DQN": HISTORY_DIR / "dqn_training_history.json",
    "REINFORCE": HISTORY_DIR / "reinforce_training_history.json"
}

for algorithm, history_path in experiments.items():

    if not history_path.exists():
        raise FileNotFoundError(history_path)

    with open(history_path, "r", encoding="utf-8") as file:
        history = json.load(file)

    if not history:
        raise ValueError(f"Empty history: {history_path}")

    rewards = [entry["reward"] for entry in history]
    steps = [entry["steps"] for entry in history]

    experiment_name = f"RepoGuard_{algorithm}"

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(
        run_name=f"{algorithm}_historical_metrics_import"
    ):

        # Record metadata
        mlflow.log_param("algorithm", algorithm)
        mlflow.log_param("episodes_recorded", len(history))
        mlflow.set_tag("source", "historical_training_history")
        mlflow.set_tag("project", "RepoGuard")

        # Log episode-wise metrics
        for entry in history:

            episode = entry["episode"]

            mlflow.log_metric(
                "episode_reward",
                entry["reward"],
                step=episode
            )

            mlflow.log_metric(
                "episode_steps",
                entry["steps"],
                step=episode
            )

            for field in ["loss", "lambda", "epsilon"]:

                value = entry.get(field)

                if value is not None:
                    metric_name = (
                        "lambda_value" if field == "lambda" else field
                    )

                    mlflow.log_metric(
                        metric_name,
                        value,
                        step=episode
                    )

        # Log aggregate metrics
        mlflow.log_metric(
            "mean_reward",
            statistics.mean(rewards)
        )

        mlflow.log_metric(
            "best_reward",
            max(rewards)
        )

        mlflow.log_metric(
            "worst_reward",
            min(rewards)
        )

        mlflow.log_metric(
            "mean_episode_steps",
            statistics.mean(steps)
        )

        # Preserve source history with this run
        mlflow.log_artifact(
            str(history_path),
            artifact_path="source_history"
        )

        print(f"\n{algorithm} metrics imported")
        print("Episodes:", len(history))
        print("Mean reward:", statistics.mean(rewards))
        print("Best reward:", max(rewards))
        print("Worst reward:", min(rewards))
        print("Run ID:", mlflow.active_run().info.run_id)

print("\nAll historical metrics imported successfully!")

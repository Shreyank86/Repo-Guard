
from pathlib import Path
import mlflow

# ------------------------------------------------
# 1. Connect to MLflow
# ------------------------------------------------

mlflow.set_tracking_uri("http://127.0.0.1:5000")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"

# ------------------------------------------------
# 2. Define existing RL artifacts
# ------------------------------------------------

experiments = {
    "DQN": {
        "checkpoint_dir": ARTIFACT_ROOT / "checkpoints" / "dqn",
        "history": ARTIFACT_ROOT / "training_history" / "dqn_training_history.json"
    },

    "REINFORCE": {
        "checkpoint_dir": ARTIFACT_ROOT / "checkpoints" / "reinforce",
        "history": ARTIFACT_ROOT / "training_history" / "reinforce_training_history.json"
    }
}

# ------------------------------------------------
# 3. Import artifacts into MLflow
# ------------------------------------------------

for algorithm, paths in experiments.items():

    checkpoint_dir = paths["checkpoint_dir"]
    history_file = paths["history"]

    if not checkpoint_dir.exists():
        raise FileNotFoundError(checkpoint_dir)

    if not history_file.exists():
        raise FileNotFoundError(history_file)

    checkpoint_files = list(checkpoint_dir.glob("*.pt"))

    if not checkpoint_files:
        raise FileNotFoundError(
            f"No checkpoint files found: {checkpoint_dir}"
        )

    experiment_name = f"RepoGuard_{algorithm}"

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(
        run_name=f"{algorithm}_existing_artifacts_import"
    ):

        # Record metadata
        mlflow.log_param("algorithm", algorithm)
        mlflow.log_param("artifact_import", "existing")
        mlflow.log_param(
            "checkpoint_count",
            len(checkpoint_files)
        )

        mlflow.set_tag("project", "RepoGuard")
        mlflow.set_tag("source", "existing_training")
        mlflow.set_tag("status", "artifact_import")

        # Upload checkpoints
        for checkpoint in checkpoint_files:

            mlflow.log_artifact(
                str(checkpoint),
                artifact_path="checkpoints"
            )

            print(f"Uploaded: {checkpoint.name}")

        # Upload training history
        mlflow.log_artifact(
            str(history_file),
            artifact_path="training_history"
        )

        print(f"Uploaded: {history_file.name}")

        print(
            f"{algorithm} Run ID:",
            mlflow.active_run().info.run_id
        )

    print(f"{algorithm} import completed!\n")

print("All RepoGuard RL artifacts imported successfully!")

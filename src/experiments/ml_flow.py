
import mlflow
import json
from pathlib import Path

# Connect to MLflow server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create an experiment
mlflow.set_experiment("RepoGuard_Test")

# Create a temporary test artifact
artifact_dir = Path("scratch/mlflow_test")
artifact_dir.mkdir(parents=True, exist_ok=True)

test_file = artifact_dir / "test_report.json"

test_file.write_text(
    json.dumps({
        "project": "RepoGuard",
        "purpose": "MLflow setup verification",
        "status": "successful"
    }, indent=4),
    encoding="utf-8"
)

# Start an MLflow run
with mlflow.start_run(run_name="initial_setup_test"):

    # Log parameters
    mlflow.log_param("algorithm", "DQN")
    mlflow.log_param("learning_rate", 0.0005)
    mlflow.log_param("gamma", 0.99)

    # Log metrics (test values only)
    mlflow.log_metric("mean_reward", 0.75)
    mlflow.log_metric("accuracy", 0.82)

    # Log artifact
    mlflow.log_artifact(
        str(test_file),
        artifact_path="test_artifacts"
    )

    # Add tags
    mlflow.set_tag("project", "RepoGuard")
    mlflow.set_tag("purpose", "initial_setup")

    print("Experiment logged successfully!")
    print("Run ID:", mlflow.active_run().info.run_id)

print("MLflow test completed!")

# RepoGuard — MLflow Experiment Tracking Integration Report

**Date:** December 1, 2026  
**Tracking Server URI:** `http://127.0.0.1:5000` (SQLite backend + `mlartifacts/`)  
**Target Experiments:** `RepoGuard_DQN`, `RepoGuard_REINFORCE`  

---

## 1. Summary of Integration

Automatic MLflow experiment tracking has been integrated directly into [`scripts/train_agent.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/train_agent.py) via a dedicated modular lifecycle tracker in [`src/repoguard/agent/mlflow_tracker.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/mlflow_tracker.py).

No RL algorithms, network architectures, reward calculations, action masking, exploration schedules, or checkpoint serialization formats were altered. Executing `train_agent.py` for either `dqn` or `reinforce` now automatically initializes, tracks, logs artifacts for, and cleanly closes an MLflow run in `RepoGuard_DQN` or `RepoGuard_REINFORCE`.

---

## 2. Files Inspected and Modified

### Files Inspected
- [`scripts/train_agent.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/train_agent.py)
- [`src/repoguard/agent/dqn.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/dqn.py)
- [`src/repoguard/agent/reinforce.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/reinforce.py)
- [`src/repoguard/agent/environment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py)
- [`src/experiments/ml_flow.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/experiments/ml_flow.py)
- [`src/experiments/log_existing_artifacts.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/experiments/log_existing_artifacts.py)
- [`src/experiments/log_training_history.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/experiments/log_training_history.py)
- [`configs/rl_config.yaml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/configs/rl_config.yaml), [`configs/model_config.yaml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/configs/model_config.yaml)
- [`tests/unit/test_two_process_recovery.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_two_process_recovery.py)

### Files Created / Modified
1. **Created [`src/repoguard/agent/mlflow_tracker.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/mlflow_tracker.py):**
   - `MLflowTrainingTracker` handling preflight server reachability check, experiment routing (`RepoGuard_DQN`, `RepoGuard_REINFORCE`), descriptive run naming (`{algo}_seed{seed}[_resume_ep{start}]_{timestamp}`), non-null parameter filtering, configuration artifact snapshot (`configuration/run_config.json`), batched per-episode metric logging with accurate step indexing, checkpoint/history deduplicated artifact logging (`checkpoints/`, `training_history/`), failure diagnostics (`diagnostics/failed_episodes.json`, `diagnostics/fatal_error.json`), and guaranteed `mlflow.end_run()` status (`FINISHED`, `KILLED`, or `FAILED`).
2. **Modified [`scripts/train_agent.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/train_agent.py):**
   - Added `--mlflow / --no-mlflow` (default: enabled) and `--mlflow-uri` (default: `http://127.0.0.1:5000`).
   - Tracked `episode_losses` per episode so loss metrics are **omitted** rather than logged as `0.0` before DQN's replay buffer reaches `batch_size`.
   - Integrated `tracker.start(...)`, `tracker.log_episode(...)`, `tracker.log_checkpoints(...)`, and `try / except / finally` calling `tracker.finalize(...)` so runs close properly on normal finish, `KeyboardInterrupt`, or uncaught failures.
   - Separated run-scoped episode statistics (`run_rewards`, `run_steps`) from rolling console history so resumed runs log only episodes `start_episode .. args.episodes` without duplicating historical episodes.
3. **Modified [`tests/unit/test_two_process_recovery.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_two_process_recovery.py):**
   - Passed `--no-mlflow` to keep offline two-process checkpoint recovery unit tests isolated from external MLflow HTTP server availability.
4. **Created [`tests/unit/test_mlflow_tracking.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_mlflow_tracking.py):**
   - Unit and offline SQLite integration tests verifying experiment routing, unreachable-server failure, loss omission before updates, artifact uploads, and two-process resume step continuity.

---

## 3. Feature Verification Status

### Implemented and Dynamically Tested Features
- **Live MLflow Server Tracking (`http://127.0.0.1:5000`):**
  - Verified fresh DQN run (`b2d4f5e9d733434f8ead5332cbea2a7c` in `RepoGuard_DQN`): 12 episodes (`--batch-size 8`), reward steps `[1..12]`, **loss steps `[4..12]`** (confirming episodes 1–3 omitted loss while buffer `< 8`), summary metrics (`mean_reward`, `best_reward`, `worst_reward`, `mean_episode_steps`, `training_duration_sec`, `completed_episodes`, `failed_episodes`, `final_epsilon`), tags, and artifacts (`checkpoints/dqn_checkpoint_ep6.pt`, `checkpoints/dqn_checkpoint_ep12.pt`, `checkpoints/dqn_policy_latest.pt`, `configuration/run_config.json`, `training_history/dqn_training_history.json`).
  - Verified resumed DQN run (`98939b2f53bf4605b39874e630b5debf` in `RepoGuard_DQN`): resumed from `dqn_checkpoint_ep12.pt` to episode 16, `resumed=True`, `start_episode=13`, logged **only steps `[13..16]`** without duplicating episodes 1–12.
  - Verified fresh REINFORCE run (`d00ae454baed42f7975a5e009c318137` in `RepoGuard_REINFORCE`): 5 episodes, logged `policy_gradient_loss`, `baseline_value`, `final_baseline`, params, tags, and artifacts.
  - Confirmed historical imported runs and existing checkpoints/JSON histories remain completely untouched.
- **Automated Unit & Integration Tests:**
  - `pytest tests/unit/test_dqn.py tests/unit/test_reinforce.py tests/unit/test_mlflow_tracking.py tests/unit/test_two_process_recovery.py -v`: **15 passed, 0 failed**.
  - Verified `ConnectionError` is raised cleanly if MLflow server is unreachable (`test_unreachable_mlflow_server_fails_clearly`).

### Implemented but Not Executed End-to-End Under Live Conditions
- **Live Frozen LLM (`--no-mock` CUDA Qwen2.5-Coder-3B-Instruct) Training with MLflow:** Smoke tests and unit tests were executed in `--mock` mode (`llm_mode=mock`); live GPU LLM parameter logging (`model_name`, `quantization_bits`, `llm_mode=live`) is implemented in `train_agent.py` but was not run on CUDA during this test pass.
- **Real Uncaught Crash / `KeyboardInterrupt` Mid-Run Against `http://127.0.0.1:5000`:** Exception/interrupt finalization paths (`training_status="failed"` / `"interrupted"`, `end_run(status="FAILED")` / `"KILLED"`, and `diagnostics/fatal_error.json`) are implemented in `MLflowTrainingTracker.finalize()` and `train_agent.py`, but only caught per-episode diagnostic logging was explicitly exercised in tests.

---

## 4. Usage & Verification Commands

### Train DQN / REINFORCE with Automatic MLflow Tracking
```bash
python scripts/train_agent.py --algo dqn --episodes 100
python scripts/train_agent.py --algo reinforce --episodes 100
```

### Opt Out Explicitly (When Running Offline / Without MLflow Server)
```bash
python scripts/train_agent.py --algo dqn --episodes 100 --no-mlflow
```

### Verify in MLflow UI
1. Ensure the MLflow server is running on `http://127.0.0.1:5000`.
2. Open `http://127.0.0.1:5000` in your browser.
3. Inspect **`RepoGuard_DQN`** (Experiment ID `2`) and **`RepoGuard_REINFORCE`** (Experiment ID `3`) for new timestamped runs, step-indexed learning curves, tags (`project`, `algorithm`, `training_status`, `training_split`, `llm_mode`, `resumed`), and uploaded `checkpoints/`, `training_history/`, and `configuration/` artifacts.

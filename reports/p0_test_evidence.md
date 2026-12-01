# RepoGuard — P0 Remediation Verification & Test Evidence

**Date:** 2026-12-02 (local workspace run after final edits on `fix/p0-pilot-readiness`)  
**Environment 1 (Primary CI Mirror):** Docker image `repoguard-ci:local` built from `deployment/docker/Dockerfile.ci` (`python:3.10.16-slim-bookworm`, PyTorch `2.14.1+cpu`, Transformers `5.20.2`, MLflow `3.18.0`, Ruff `0.17.6`, non-root `ciuser`, `HF_HUB_OFFLINE=1`)  
**Environment 2 (Local `.venv`):** Windows Python `3.10.0` (used for DVC data tests that require local `data/` benchmark/index artifacts)

---

## Verified Execution Results (Post-Final-Edit)

### 1. Docker Image Build (`repoguard-ci:local`)
- **Command:** `docker build -t repoguard-ci:local -f deployment/docker/Dockerfile.ci .`
- **Outcome:** `exit 0` (`No broken requirements found.`, editable `repoguard-0.1.0` built, `ciuser` created).

### 2. CI Stage 2 Static, Dependency, & Lint Checks (Inside `repoguard-ci:local`)
- **YAML Parse (`configs/*.yaml`, `.github/workflows/ci.yml`):** `7 files`, all `YAML OK`.
- **`python -m compileall -q src scripts tests`:** `exit 0`.
- **`python -m pip check`:** `No broken requirements found.`
- **Heredoc Core Imports (`repoguard, torch, transformers, sentence_transformers, mlflow, faiss`):** `Imports OK: 2.14.1+cpu 5.20.2 3.18.0`.
- **Ruff Critical (`ruff check --select E9,F63,F7,F82 src/ scripts/ tests/`):** `All checks passed!`
- **Ruff Strict (`mlflow_tracker.py`, CI test list + modified/created P0 modules `config_loader.py`, `cache.py`, `action_executor.py`, `environment.py`, `test_p0_remediation.py`):** `All checks passed!`

### 3. CI Stage 3 Unit Tests (Inside `repoguard-ci:local`)
- **Command:** `docker run --rm repoguard-ci:local pytest -m "not integration and not dvc_data" -v --tb=short`
- **Result:** **`251 passed, 10 deselected` in 19.93s** (`exit 0`)
- **Includes New P0 Suite:** `tests/unit/test_p0_remediation.py` (`11/11 passed`), covering:
  - Live-LLM defaults & fail-fast `ModelInferenceError` without `MockLLM` fallback
  - YAML config loading & live-LLM startup guard
  - CLI `--help` + `--mock` default `False` across `train_agent.py`, `evaluate_rl.py`, `run_episodes.py`
  - `OperationCache` provenance key isolation, legacy entry rejection, and empty-cache persistence
  - Bounded source `INSPECT`, traversal rejection, empty failure handling, `0` LLM token accounting
  - `VERIFY` empty draft rejection, zero-claim `unsupported` warning, and stale draft invalidation
  - 18-dim `StateVector` `[0.0, 1.0]` bounds and zero ground-truth label leakage
  - `_compute_answer_outcome` alignment (`expected_facts` full/partial match, irrelevant verified side-claim penalty, zero-claim penalty, refuted/trap `-lambda`, `ABSTAIN` rewards)

### 4. CI Stage 4 Integration & Recovery Tests (Inside `repoguard-ci:local`)
- **Command:** `docker run --rm repoguard-ci:local pytest -m "integration and not dvc_data" -v --tb=short`
- **Result:** **`6 passed, 255 deselected` in 34.85s** (`exit 0`)
  - `tests/integration/test_pipeline_integration.py`: `3 passed`
  - `tests/unit/test_mlflow_tracking.py`: `1 passed` (`integration`-marked test; remaining `3` passed in unit run)
  - `tests/unit/test_two_process_recovery.py`: `2 passed`

### 5. CI Stage 5 CLI Entrypoints & Fixture Index Check (Inside `repoguard-ci:local`)
- **Scripts Checked (`--help`):** `train_agent.py`, `evaluate_rl.py`, `build_index.py`, `validate_index.py`, `search_index.py`, `evaluate_phase2.py`, `run_episodes.py` — all exited `0`.
- **Fixture Validation:** `python scripts/validate_index.py --repo tests/fixtures/indexer_repo --index tests/fixtures/indexes/indexer_repo` -> `PASS: no mismatches between index and source`, `CLI_CHECKS_OK`.

### 6. DVC Benchmark/Index Suite & Notebook Validation (Local `.venv`)
- **Command:** `.\.venv\Scripts\python.exe -m pytest -m dvc_data -v --tb=short`
- **Result:** **`4 passed, 257 deselected` in 10.83s** (`exit 0`; `test_phase2_benchmark.py` `3 passed`, `test_verifier.py` `1 passed`).
- **Notebook JSON Check:** `notebooks/01_train_colab.ipynb` parsed cleanly (`38` cells).

---

## Explicitly Unverified Outside Colab / GPU Hardware
- **Live Qwen2.5-Coder-3B-Instruct 4-bit NF4 GPU inference** (`NOT VERIFIED` locally; no CUDA GPU weights downloaded in sandboxed CI).
- **Google Colab Drive end-to-end execution** (`NOT VERIFIED` locally; requires Colab runtime and Google Drive mount).

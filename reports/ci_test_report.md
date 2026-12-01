# RepoGuard — Stage 1 GitHub Actions CI & Layered Testing Report

**Date:** December 1, 2026  
**Workflow File:** [`.github/workflows/ci.yml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/.github/workflows/ci.yml)  
**Triggers:** `push` to `main`, `pull_request` targeting `main`, `workflow_dispatch`  

---

## 1. Layered Testing Strategy

RepoGuard's CI pipeline separates static validation, fast deterministic unit tests, multi-component integration tests, and DVC-backed dataset checks using explicit Pytest markers registered in [`pyproject.toml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/pyproject.toml):

| Layer | CI Job / Command | Scope Covered | Hardware / Network |
|---|---|---|---|
| **Layer 0: Lint, Syntax & Static** | `lint-and-static`<br>`compileall`, `pip check`, `ruff` | YAML schema validation (`.github/workflows/ci.yml` + `configs/*.yaml`), Python bytecode compilation, blocking Ruff syntax/undefined checks (`E9,F63,F7,F82`), strict Ruff checks on CI & MLflow modules, advisory style + `S` security + `pip-audit` | Ubuntu CPU, no GPU |
| **Layer 1: Fast Unit Tests** | `unit-tests` (Python `3.10`, `3.11`)<br>`pytest -m "not integration and not dvc_data"` | DQN, REINFORCE, `RepoGuardEnv`, action masking, `OperationCache`, `RepoGuardPolicy`, `MockLLM` & baselines, repository parser/callgraph/indexer, retrieval & signals, AST claim extractor & verifier, benchmark JSONL schema & split-leakage validation, MLflow unit logic (`sqlite:///` + connection error) | Ubuntu CPU, deterministic fixtures (`tests/fixtures/`) & mocks, zero LLM downloads |
| **Layer 2: Integration Tests** | `integration-tests` (Python `3.10`)<br>`pytest -m "integration and not dvc_data"` + CLI `--help` | Repository ingestion (`build_index` → `load_index` → `verify`), RL env → DQN/REINFORCE update → checkpoint → `RepoGuardPolicy` serving, two-process DQN & REINFORCE checkpoint recovery, end-to-end `train_agent.py` + MLflow SQLite fresh/resume tracking | Ubuntu CPU, zero GPU, zero external MLflow/LLM server |
| **Layer 3: DVC Dataset Validation (Local / Post-DVC Only)** | `pytest -m dvc_data` | Validates the full 60-case DVC-tracked `data/questions/phase2_benchmark_v1.jsonl` split breakdown (`36 train / 12 val / 12 test`) | Excluded from standard no-DVC CI (`not dvc_data`) |
| **Layer 4: Docker Build Validation** | `docker-validation` | Validates `Dockerfile` / `deployment/docker/Dockerfile` when present | Pending Stage 2 (no `Dockerfile` checked in for Stage 1) |

---

## 2. CI Readiness Refactors Made (Without Altering RL Logic)

On a fresh GitHub Actions `git clone`, DVC-ignored folders (`data/indexes/*`, `data/questions/phase2_benchmark_v1.jsonl`) are not present. To ensure fast unit and integration tests run reliably on standard runners without silently skipping failing tests:
1. Added committed deterministic CI fixture dataset [`tests/fixtures/benchmark_ci_fixture.jsonl`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/fixtures/benchmark_ci_fixture.jsonl) (6 cases: 2 train / 2 validation / 2 test) and shared workspace builder `ci_benchmark_workspace` in [`tests/conftest.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/conftest.py) backed by the committed `hashing` index [`tests/fixtures/indexes/indexer_repo`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/fixtures/indexes/indexer_repo).
2. Updated [`tests/unit/test_environment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_environment.py), [`tests/test_llm.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/test_llm.py), [`tests/unit/test_two_process_recovery.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_two_process_recovery.py), and [`tests/unit/test_mlflow_tracking.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_mlflow_tracking.py) to execute against `ci_benchmark_workspace` / committed fixtures instead of requiring DVC-ignored `data/` files or downloading `sentence-transformers`.
3. Added [`tests/unit/test_benchmark_validation.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_benchmark_validation.py) (6 tests covering schema, split boundaries, duplicate questions/IDs, commit reuse across repos, and `validate_indexes`) and [`tests/integration/test_pipeline_integration.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/integration/test_pipeline_integration.py) (3 integration tests).
4. Marked [`tests/unit/test_phase2_benchmark.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_phase2_benchmark.py) with `@pytest.mark.dvc_data` so standard CI excludes it cleanly via `-m "not dvc_data"` while local runs continue verifying the full 60-case DVC snapshot.
5. Migrated deprecated `[tool.ruff]` settings in [`pyproject.toml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/pyproject.toml) to `[tool.ruff.lint]` and added `per-file-ignores` for `E402` in `scripts/*.py` and `src/repoguard/agent/environment.py`.

---

## 3. Local Validation Results (Executed After Final Edits)

| Check Command | Scope | Result | Timing | Notes |
|---|---|---|---|---|
| YAML validation (`yaml.safe_load`) | `configs/*.yaml` (6 files) + `.github/workflows/ci.yml` | **7/7 Passed** | < 1s | Valid YAML syntax across all configs & CI workflow |
| `python -m compileall -q src scripts tests` | All Python files | **Passed (Exit 0)** | < 1s | Zero syntax errors |
| `ruff check --select E9,F63,F7,F82 src/ scripts/ tests/` | Whole repository | **Passed (Exit 0)** | < 1s | Zero syntax or undefined-name issues |
| `ruff check` on CI & new modules | `mlflow_tracker.py`, `conftest.py`, `test_llm.py`, `test_environment.py`, `test_benchmark_validation.py`, `test_mlflow_tracking.py`, `test_two_process_recovery.py`, `test_pipeline_integration.py` | **All checks passed (Exit 0)** | < 1s | Zero warnings or errors |
| `pytest -m "not integration and not dvc_data" -v` | Layer 1 Fast Unit Tests (241 selected) | **238 passed, 3 skipped** | 53.98s | 3 Windows-specific skips (`test_parser.py:269` symlinks; `test_retrieval.py:46` & `test_retriever.py:253` `faiss` not installed on Windows) |
| `pytest -m "integration and not dvc_data" -v` | Layer 2 Integration Tests (6 selected) | **6 passed** | 100.74s | Covers ingestion/indexer/verifier, RL env + policy serving, 2-process recovery, and MLflow SQLite resume |
| `pytest -m "dvc_data" -v` | Layer 3 Local DVC Benchmark (3 selected) | **3 passed** | 7.07s | Verified locally against `data/questions/phase2_benchmark_v1.jsonl` |
| `train_agent.py --help` & `evaluate_rl.py --help` | CLI entrypoints | **Passed (Exit 0)** | ~2s | Both scripts parse arguments cleanly |

**Total tests verified locally across all layers:** `250` collected (`247` passed + `3` Windows-only skipped guards, `0` failed).

### Pre-Existing Repository Lint Debt (Advisory in CI)
Running full `ruff check src/ tests/ scripts/` across untouched legacy files reports pre-existing style diagnostics (e.g., `B905 zip()`, `SIM105 try/except/pass`, `ARG002`, `I001`, `F401`, `UP015`). To avoid altering untouched RL modules (`dqn.py`, `reinforce.py`, `environment.py`) during Stage 1 CI setup, CI runs full-repo Ruff + `ruff check --select S` + `pip-audit` as visible **advisory** steps while enforcing **blocking** checks on syntax/undefined names and all CI/MLflow modules.

---

## 4. Untested / Deferred Components in Standard CI

The following components are intentionally **not executed** on standard GitHub-hosted CPU runners and are explicitly separated rather than silently skipped:
1. **DVC-Tracked 60-Case Benchmark (`dvc_data`):** `tests/unit/test_phase2_benchmark.py` requires `data/questions/phase2_benchmark_v1.jsonl` (managed by DVC). Verified locally (`3/3 passed`), excluded in CI until DVC remote storage is configured.
2. **Live Frozen LLM Inference (`Qwen/Qwen2.5-Coder-3B-Instruct`, 4-bit NF4 CUDA):** Requires NVIDIA GPU + multi-GB model weights. Standard CI tests inference pipelines using `MockLLM` (`LLMService(mock_mode=True)`).
3. **Full-Scale RL Training & Held-Out Test Evaluation:** Full 2,000-episode DQN / 1,500-episode REINFORCE runs and `evaluate_rl.py` sweeps on `requests` are excluded from push/PR CI; executed separately on Colab GPU.
4. **Personal HTTP MLflow Server (`http://127.0.0.1:5000`):** CI validates MLflow integration against ephemeral local `sqlite:///` backends and verifies fail-fast `ConnectionError` on unreachable HTTP URIs without needing a running personal server.
5. **FastAPI Application & Entrypoint (`repoguard.api.main`):** `pyproject.toml` lists script entrypoint `repoguard = "repoguard.api.main:start"`, and `configs/config.yaml` / `Makefile` reference `repoguard.api.main:app`, but no `src/repoguard/api/` runtime modules exist in the repository yet (deferred to Phase 3).
6. **Docker Build Validation:** No `Dockerfile` or `deployment/docker/Dockerfile` exists in Stage 1; the `docker-validation` job checks for its presence and cleanly logs deferral until Stage 2 containerization.

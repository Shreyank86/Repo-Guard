# RepoGuard — Docker-Based CI Implementation Report

**Date:** December 1, 2026  
**CI Dockerfile:** [`deployment/docker/Dockerfile.ci`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/deployment/docker/Dockerfile.ci)  
**Workflow File:** [`.github/workflows/ci.yml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/.github/workflows/ci.yml)  
**Docker Ignore:** [`.dockerignore`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/.dockerignore)

---

## 1. Files Created and Modified

### Created
- [`deployment/docker/Dockerfile.ci`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/deployment/docker/Dockerfile.ci): Dedicated CPU-only CI container image definition kept separate from any production deployment Dockerfile.
- [`.dockerignore`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/.dockerignore): Excludes local virtual environments, secrets (`.env`, `.env.*`, `*.pem`, `*.key`), DVC-managed datasets (`data/repos`, `data/indexes`, `data/questions`, `data/baseline`, etc.), MLflow local artifacts/DB (`mlruns`, `mlartifacts`, `mlflow.db`), checkpoints/weights (`*.pt`, `*.pth`, `*.faiss`, `*.safetensors`, etc.), and caches from the Docker build context.
- [`reports/docker_ci_implementation_report.md`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/reports/docker_ci_implementation_report.md): This implementation and validation report.

### Modified
- [`.github/workflows/ci.yml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/.github/workflows/ci.yml): Converted from host-runner Python installation (`actions/setup-python@v5` + host `pip install`) to Docker-based execution across 6 CI stages while preserving `push`/`pull_request` triggers (`main`, `dev`), `workflow_dispatch`, `concurrency`, `contents: read` permissions, pytest marker exclusions, and non-zero failure propagation.
- [`tests/unit/test_verifier.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_verifier.py#L24-L41): Added `@pytest.mark.dvc_data` to `test_rejects_baseline_job_claim_in_unindexed_file`, which reads DVC-tracked `data/baseline/raw_outputs.jsonl` (not committed to git and excluded from the CI container), so `not dvc_data` CI runs exclude it cleanly alongside `tests/unit/test_phase2_benchmark.py`.
- [`src/repoguard/agent/mlflow_tracker.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/mlflow_tracker.py#L206-L207): Combined nested `elif algo.lower() == "reinforce": if baseline is not None:` into a single `elif` condition to satisfy Ruff `0.17.6` rule `SIM102` (carried forward from pre-existing working-tree fix).

*(Note: Stale untracked root draft files `Dockerfile` and `docker-compose.yml` from an earlier partial draft were removed to avoid duplicating Dockerfiles and to keep the CI image strictly under `deployment/docker/Dockerfile.ci`. No RL algorithms, reward functions, training data, benchmark splits, or model checkpoints were modified.)*

---

## 2. Docker Image Configuration

- **Base image:** `python:3.10.16-slim-bookworm` (explicitly pinned patch release, matching `requires-python = ">=3.10"` and `target-version = "py310"` in [`pyproject.toml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/pyproject.toml)).
- **Working directory:** `/workspace`
- **System packages:** Minimal `git` and `curl` via `apt-get` (`--no-install-recommends`, apt lists cleaned).
- **Environment variables:**
  - `PYTHONUNBUFFERED=1`, `PYTHONDONTWRITEBYTECODE=1`
  - `PIP_NO_CACHE_DIR=1`, `PIP_DISABLE_PIP_VERSION_CHECK=1`
  - `TOKENIZERS_PARALLELISM=false`, `MLFLOW_DISABLE_AGENT_HINT=1`
  - `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` (prevents accidental HuggingFace model weight downloads during offline CI runs)
- **User isolation:** Non-root user `ciuser` (`uid=1000`) owning `/workspace`.
- **Image size (local build `repoguard-ci:local`):** `2.94GB` disk usage (`636MB` content size), CPU-only (`torch 2.14.1+cpu`, zero NVIDIA/CUDA packages).
- **Default command:** `pytest -m "not integration and not dvc_data" -v --tb=short`.

---

## 3. Dependency Installation Strategy

1. **Layer caching:** Dependency metadata (`requirements.txt`, `pyproject.toml`, `setup.py`, `README.md`) is copied before source/test directories (`src/`, `scripts/`, `configs/`, `tests/`, `data/retrieval/`, `.github/workflows/ci.yml`), so source or test edits reuse cached `apt` and `pip` layers.
   - Observed locally: editing [`tests/unit/test_verifier.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_verifier.py) produced a cached rebuild in ~10s where layers `[1/13]` through `[8/13]` were `CACHED`.
2. **CPU-only PyTorch first:** Installs `torch>=2.1.0` from `https://download.pytorch.org/whl/cpu` (resolved to `2.14.1+cpu`) before installing [`requirements.txt`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/requirements.txt), preventing PyPI from pulling GPU/CUDA wheels.
3. **Existing dependency config reuse:** Installs project dependencies directly from [`requirements.txt`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/requirements.txt) without duplicating dependency lists.
4. **CI & tracking tools:** Installs `mlflow>=2.10.0` (resolved `3.18.0`), pinned `ruff==0.17.6`, `pytest-cov>=4.1.0` (`7.1.0`), `mypy>=1.8.0`, `types-pyyaml>=6.0.12`, and `pip-audit>=2.7.0`.
5. **Package installation & verification:** Installs RepoGuard in editable mode via `pip install -e . --no-deps` and verifies consistency with `python -m pip check` (`No broken requirements found.`).

---

## 4. CI Execution Stages

All project dependency installation, linting, static checks, tests, and CLI validation run inside `repoguard-ci:${{ github.sha }}` (zero `actions/setup-python` or host `pip install` steps in [`.github/workflows/ci.yml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/.github/workflows/ci.yml)):

1. **`build-ci-image` (Stage 1 — Build CI Docker Image):**
   - Uses `docker/setup-buildx-action@v3` and `docker/build-push-action@v6` (`file: deployment/docker/Dockerfile.ci`) with GitHub Actions layer cache (`cache-from: type=gha`, `cache-to: type=gha,mode=max`).
   - Runs container sanity check verifying CPU-only PyTorch (`not torch.cuda.is_available()`) and non-root execution (`uid=1000`).
2. **`lint-and-static` (Stage 2 — Lint, Syntax & Static Checks):**
   - Loads cached CI image and runs inside `docker run --rm`:
     - YAML schema parsing for `configs/*.yaml` and `.github/workflows/ci.yml`
     - `python -m compileall -q src scripts tests`
     - `python -m pip check`
     - Blocking `ruff check --select E9,F63,F7,F82 src/ scripts/ tests/`
     - Blocking strict `ruff check` on CI and MLflow modules
     - Advisory (`continue-on-error: true`) full-repo `ruff check`, `ruff check --select S src/repoguard`, and `pip-audit`
3. **`unit-tests` (Stage 3 — Fast Unit Tests):**
   - Verifies `pip check` and core imports (`repoguard`, `torch`, `transformers`, `sentence_transformers`, `mlflow`, `faiss`).
   - Runs `pytest -m "not integration and not dvc_data" -v --tb=short` inside the container.
4. **`integration-tests` (Stage 4 — Integration & Recovery Tests):**
   - Runs `pytest -m "integration and not dvc_data" -v --tb=short` inside the container (CPU-only, `MockLLM`, ephemeral `sqlite:///` MLflow tracking, deterministic fixtures).
5. **`cli-checks` (Stage 5 — CLI Entrypoint Validation):**
   - Runs `--help` checks inside the container for `scripts/train_agent.py`, `scripts/evaluate_rl.py`, `scripts/build_index.py`, `scripts/validate_index.py`, `scripts/search_index.py`, `scripts/evaluate_phase2.py`, and `scripts/run_episodes.py`, plus `validate_index.py` against `tests/fixtures/indexer_repo` and `tests/fixtures/indexes/indexer_repo`.
6. **`production-docker-validation` (Stage 6 — Production Dockerfile Validation):**
   - Runs separately from `deployment/docker/Dockerfile.ci`, checking for `deployment/docker/Dockerfile` or `Dockerfile` and building it if present; in the current Stage 1 repository (where no production Dockerfile exists yet), it logs deferral without conflating it with the CI image.

---

## 5. Tests Executed and Results (Inside `repoguard-ci:local`)

All checks below were executed locally inside the built `repoguard-ci:local` Docker container (`Python 3.10.16`, `torch 2.14.1+cpu`, `transformers 5.20.2`, `mlflow 3.18.0`, `faiss 1.16.0`, `ruff 0.17.6`, `uid=1000`):

| Check / Suite | Command Executed in Container | Result |
|---|---|---|
| Image build & layer cache | `docker build -t repoguard-ci:local -f deployment/docker/Dockerfile.ci .` | **Passed** (exit `0`; cached rebuild reused apt + pip layers) |
| YAML validation | `yaml.safe_load(...)` on `configs/*.yaml` + `.github/workflows/ci.yml` | **Passed** (7/7 files `YAML OK`) |
| Syntax & dependency check | `python -m compileall -q src scripts tests` & `python -m pip check` | **Passed** (`No broken requirements found.`) |
| Blocking Ruff checks | `ruff check --select E9,F63,F7,F82 src/ scripts/ tests/` & strict module check | **Passed** (`All checks passed!`) |
| Layer 1 unit tests | `pytest -m "not integration and not dvc_data" -v --tb=short` | **240 passed**, 10 deselected (`0` failed, `0` skipped) in `11.34s` |
| Layer 2 integration tests | `pytest -m "integration and not dvc_data" -v --tb=short` | **6 passed**, 244 deselected (`0` failed) in `34.43s` |
| CLI entrypoint & fixture validation | `--help` on 7 CLI scripts + `validate_index.py` on fixture repo/index | **Passed** (exit `0`; 17 definitions, 17 ranges, 27 params, 24 edges, 20 passages, `0` issues) |
| Failure propagation check | `pytest` on temporary failing test inside `docker run --rm` | **Confirmed** (`1 failed`, container exited `1`) |
| Host runner isolation check | `git grep -n "setup-python\|pip install" -- .github/workflows/ci.yml` | **Confirmed** (0 matches) |

### Advisory Checks Observed
- `ruff check src/ scripts/ tests/`: exited `1` with **51 pre-existing style diagnostics** across untouched legacy files (`scripts/evaluate_baseline.py`, `scripts/evaluate_rl.py`, `src/repoguard/llm.py`, etc.).
- `ruff check --select S src/repoguard`: exited `1` with **23 pre-existing advisory security/lint findings** (e.g., `S110`, `S311`, `S101`, `S603`, `S607`).
- `pip-audit`: exited `1` reporting **65 known vulnerabilities across 4 installed packages** (`filelock 4.1.0`, `pillow 12.3.0`, `setuptools 78.1.0`, `wheel 0.45.1`), skipping local `repoguard (0.1.0)` and `torch (2.14.1+cpu)`.

---

## 6. Failing or Skipped Tests

- **Failing tests:** `0` failing tests in both Layer 1 unit tests (`240/240` passed) and Layer 2 integration tests (`6/6` passed).
- **Skipped tests:** `0` skipped tests in the Linux CI container (both symlink tests in `tests/unit/test_parser.py` and `faiss` tests in `tests/unit/test_retrieval.py` / `tests/unit/test_retriever.py` executed and passed inside the Linux container).
- **Deselected (`dvc_data`):** `4` tests require DVC-pulled files in `data/` and are intentionally excluded from non-DVC CI via `not dvc_data`:
  - `tests/unit/test_phase2_benchmark.py` (3 tests requiring `data/questions/phase2_benchmark_v1.jsonl`)
  - `tests/unit/test_verifier.py::test_rejects_baseline_job_claim_in_unindexed_file` (1 test requiring `data/baseline/raw_outputs.jsonl`)

---

## 7. Known Limitations

1. **No production Dockerfile yet:** Neither `deployment/docker/Dockerfile` nor a root production `Dockerfile` exists in Stage 1 (the FastAPI module `repoguard.api.main` referenced in [`pyproject.toml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/pyproject.toml) is not yet implemented). Stage 6 validates a production Dockerfile automatically once added.
2. **DVC datasets excluded in standard CI:** The 4 `dvc_data` tests do not run on standard GitHub-hosted CI because DVC remote credentials/data are not pulled in CI.
3. **Single pinned Python version in CI container:** `deployment/docker/Dockerfile.ci` pins `python:3.10.16-slim-bookworm` rather than building a multi-version Python matrix, trading matrix breadth for single-image build speed and cache reuse.
4. **GitHub Actions runner execution not triggered locally:** Local validation proved Docker build, caching, lint, unit/integration tests, CLI checks, and exit-code propagation on Docker Desktop `29.4.0` (`linux/amd64`), while GitHub Actions `type=gha` Buildx cache behavior will be exercised on the first push/PR to `main` or `dev`.

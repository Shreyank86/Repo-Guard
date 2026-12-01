# RepoGuard — P0 Critical Remediation Report

**Branch:** `fix/p0-pilot-readiness` (branched from `dev` @ `0d4c50b`)  
**Scope:** Controlled P0 remediation (`F-08` through `F-16`, `F-24`) per `reports/repoguard_codebase_readiness_audit.md`  
**Target Milestone:** 20-question interactive RL pilot readiness using live frozen `Qwen/Qwen2.5-Coder-3B-Instruct` (`4-bit NF4`, `revision="main"`)  
**Non-Goals Preserved:** No benchmark edits, no index rebuilds, no checkpoint retraining, no ChromaDB backend rewrite, no P1/P2 scope expansion, and legacy `data/cache/operations.db` preserved untouched.

---

## Executive Summary

All P0 engineering fixes (`P0-1` through `P0-10`) are implemented and verified under offline/CI Docker containers (`repoguard-ci:local`) and local DVC validation tests. Every one of the 261 collected pytest cases passes across unit (`251`), integration (`6`), and DVC-data (`4`) slices, alongside YAML parsing, bytecode compilation, dependency consistency (`pip check`), strict Ruff lint checks, and CLI entrypoint verification.

**Important Scope Boundary:** Live GPU inference against Hugging Face weights (`Qwen/Qwen2.5-Coder-3B-Instruct` 4-bit NF4) and Colab Drive execution are **not run locally** (no live model weights downloaded in sandboxed CI); they remain explicitly gated for the Google Colab T4/A100 20-question pilot checklist in [repoguard_pilot_readiness_checklist.md](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/reports/repoguard_pilot_readiness_checklist.md).

---

## Finding-by-Finding Remediation Matrix

### P0-1 (`F-16`) — Docker CI Workflow Syntax & Advisory Checks
- **File Modified:** `.github/workflows/ci.yml`
- **Root Defect Fixed:**
  1. Single-quoted inline `bash -c` containing nested single-quoted Python print strings broke shell quoting (`ci.yml` L137–140).
  2. Full-repo `ruff check src/ scripts/ tests/` and security scan `ruff check --select S src/repoguard` needed separation from blocking strict gates.
- **Changes Made:**
  - Replaced single-quoted inline Python execution with stdin-piped heredoc (`docker run --rm -i "${{ env.CI_IMAGE }}" bash -euo pipefail <<'EOF'`).
  - Preserved strict CI lint gate cleanly while isolating repo-wide style/security audits with `continue-on-error: true`.
- **Verification:** `yaml.safe_load` succeeded across `.github/workflows/ci.yml` and all 6 YAML configs; heredoc import block executed verbatim inside `repoguard-ci:local` (`exit 0`).

### P0-2 (`F-09`) — Remove Silent `MockLLM` Defaults & Enforce Fail-Fast Initialization
- **Files Modified / Added:**
  - `src/repoguard/llm.py`
  - `src/repoguard/agent/config_loader.py` (new shared helper)
  - `src/repoguard/agent/action_executor.py`, `src/repoguard/agent/environment.py`
  - `scripts/train_agent.py`, `scripts/evaluate_rl.py`, `scripts/run_episodes.py`
- **Root Defect Fixed:** `get_llm_service()`, CLI `--mock` flags, and default constructors defaulted silently to `MockLLM`, risking mock-generated RL runs pretending to evaluate live Qwen.
- **Changes Made:**
  - Changed `LLMService` / `get_llm_service()` / `ActionExecutor` / `RepoGuardEnv` defaults to `mock_mode=False` and explicit `revision="main"`.
  - `_init_model()` passes `revision` in `load_kwargs` and raises `ModelInferenceError` on tokenizer/model load failure — never falling back to `MockLLM`.
  - Changed CLI `--mock` to `argparse.BooleanOptionalAction` with `default=False` across `train_agent.py`, `evaluate_rl.py`, and `run_episodes.py`.
  - Added `LLMService.runtime_info()` and `build_llm_service()` startup logging plus assertion failure if `MockLLM` is unexpectedly active when `mock_mode=False`.

### P0-3 (`F-14`) — Operation Cache Key Provenance & Legacy Isolation
- **Files Modified:** `src/repoguard/agent/cache.py`, `src/repoguard/agent/action_executor.py`
- **Root Defect Fixed:**
  1. Cache keys omitted model identity, revision, mock status, quantization bits, prompt template version/hash, evidence hash, and generation config.
  2. **Hidden Empty-Cache Bug Uncovered During Testing:** `OperationCache.__len__()` returned `0` on a fresh database, causing `if self.cache:` in Python to evaluate `False` and skip persisting entries into empty caches.
- **Changes Made:**
  - Migrated active default cache DB to `data/cache/operations_v2.db` (`CACHE_SCHEMA_VERSION = "v2"`), preserving legacy `data/cache/operations.db` untouched (`DEFAULT_LEGACY_DB_FILE`).
  - Added `PROMPT_VERSION = "v2_structural"` and full `_generation_cache_inputs(...)` hashing `cache_version`, `index_id`, `mode`, `question`, `context_hash`, `model_name`, `model_revision`, `is_mock`, `quantization_bits`, `prompt_version`, `prompt_hash`, and `generation_config`.
  - Added `_cache_entry_valid(...)` defense-in-depth check rejecting mismatched `is_mock` or `model_name` entries.
  - Added `OperationCache.__bool__() -> True` and replaced `if self.cache:` checks with explicit `if self.cache is not None:` in `action_executor.py`.

### P0-4 (`F-10`, `F-12`) — Genuine `VERIFY` Draft Lifecycle & Stale Invalidation
- **Files Modified:** `src/repoguard/agent/action_executor.py`, `src/repoguard/agent/environment.py`
- **Root Defect Fixed:** `VERIFY` previously verified synthetic/dummy draft strings, failed to store drafts per context hash, did not invalidate stale drafts on new `SEARCH`/`INSPECT` evidence, and could mark 0-claim outputs favorably.
- **Changes Made:**
  - `RepoGuardEnv` tracks `last_draft_text`, `last_draft_context_hash`, `last_draft_mode`, and `_charged_draft_keys` to avoid double-charging identical context drafts while strictly invalidating drafts via `_invalidate_draft()` whenever `SEARCH` or `INSPECT` updates evidence.
  - `ActionExecutor.execute_verify()` rejects empty/whitespace drafts (`success=False`, `verdict="unsupported"`), logs warnings when 0 structural claims are extracted (`verdict="unsupported"`), and computes `verify_support` strictly from verified vs total/refuted claims (`0.0` if any claim is refuted).

### P0-5 (`F-13`) — Bounded Local Source `INSPECT` with 0 LLM Tokens
- **Files Modified:** `src/repoguard/agent/action_executor.py`, `src/repoguard/agent/environment.py`
- **Root Defect Fixed:** Bounded inspection truncation, path traversal guards, `evidence_pool[0]` replacement/preservation, and zero-token accounting were inconsistent.
- **Changes Made:**
  - `execute_inspect()` enforces `safe_join(repo_path.resolve(), ...)` (rejecting path traversal cleanly), reads bounded windows (`max_lines=80`, `max_chars=3200`), returns `success=False` (`error="empty_inspection"`) on empty results, and records `source`, `source_lines`, `source_chars`, `source_tokens_est`, `truncated`, `latency_ms`, and `cache_hit`.
  - `RepoGuardEnv.step(RLAction.INSPECT)` updates `evidence_pool[0]`, charges `0` LLM tokens, invalidates prior drafts, and blocks repeated `INSPECT` calls via `valid_action_mask()`.

### P0-6 (`F-11`) — Repaired 18-Dimensional `StateVector` & Normalization
- **Files Modified:** `src/repoguard/schemas.py`, `src/repoguard/agent/environment.py`, `docs/state_signals.md`
- **Root Defect Fixed:** Indices 6–9 (`p_*`) and 12 (`sample_consistency`) were dead constant zeros, while `risk_lambda` was unnormalized `[0.25, 5.0]` outside `[0, 1]`.
- **Changes Made:**
  - Replaced dead fields with active signals from `FreeSignals` and verifier feedback: `file_found`, `symbol_in_named_file`, `evidence_count`, `missing_evidence`, and `verify_support`.
  - Added `StateVector.from_free_signals(sig, risk_lambda=...)` and `normalize_entropy()` (`min(1.0, entropy / 3.0)`), normalizing `risk_lambda / 5.0` in `to_tensor()` with strict clamping to `[0.0, 1.0]`.
  - Documented the 18 features and explicit **checkpoint semantic incompatibility** (legacy mock checkpoints must not be resumed) in `docs/state_signals.md`.

### P0-7 & P0-9 (`F-08`, `F-10`, `F-24`) — Grounded Reward Alignment & Structural Prompts
- **Files Modified:** `src/repoguard/agent/environment.py`, `src/repoguard/agent/action_executor.py`
- **Root Defect Fixed:** Arbitrary verified side-claims could score `+1.0` without matching `expected_facts`; prompts did not steer LLM phrasing toward extractor-supported structural assertions.
- **Changes Made:**
  - Added `DIRECT_SYSTEM_PROMPT` and `EVIDENCE_SYSTEM_PROMPT` instructing backticked identifiers, structural claim sentence forms, and explicit `ABSTAIN` when unsure.
  - Updated `_compute_answer_outcome()` to check `_matches_fact(fact, item, index)` against `BenchmarkCase.expected_facts`:
    - Full required fact match + all verified -> `+1.0`
    - Partial match without refutation -> `+0.5 * (matched_facts / required_facts)`
    - Verified irrelevant side-claims (0 matched required facts) -> `-0.1 * min(lambda, 2.0)`
    - Zero / unverifiable claims -> `-0.2 * min(lambda, 2.5)`
    - Refuted claim or trap answer -> `-lambda`
    - `ABSTAIN` -> `0.0` (trap) / `-0.25` (answerable)

### P0-8 (`F-15`) — YAML Config Integration & Colab Notebook Repair
- **Files Modified / Added:** `src/repoguard/agent/config_loader.py`, `scripts/train_agent.py`, `scripts/evaluate_rl.py`, `scripts/run_episodes.py`, `notebooks/01_train_colab.ipynb`
- **Root Defect Fixed:** CLI runners hardcoded parameters rather than reading `configs/rl_config.yaml` and `configs/model_config.yaml` (e.g., DQN synced targets every 50 episodes instead of YAML `target_update_interval: 100`); Colab notebook pulled hardcoded `main`, missed `--no-mock`, lacked MLflow SQLite URI on Drive, used legacy `operations.db`, and risked resuming incompatible checkpoints.
- **Changes Made:**
  - Wired `load_runtime_configs()` and `build_env_kwargs()` into `train_agent.py`, `evaluate_rl.py`, and `run_episodes.py` (including `gamma`, `target_update_interval=100`, `epsilon_*`, `c_token`, `c_step`, `token_budget_ref`, and generation configs).
  - Updated `notebooks/01_train_colab.ipynb` Cells 6, 8, 10, 19, 21, 23, 27, 29, 31, 33, 37 (`TARGET_BRANCH`, pinned `numpy>=1.24.0,<2.5.0` + `mlflow>=2.10.0` + `bitsandbytes>=0.43.0`, `--no-deps` editable install, explicit `--no-mock` on live runs, explicit `mock_mode=True` in contract test cell, `sqlite:////content/drive/MyDrive/RepoGuard/mlflow.db`, `operations_live_v2.db`, and isolated `checkpoints/v2_live/` directories).

---

## Pre-Existing Uncommitted Items Left Untouched
Per workspace instructions, pre-existing changes on `dev` were preserved intact:
- `.dockerignore`, `.gitignore`, `data/repos/.gitkeep` deletion, `scripts/export_to_chromadb.py`, `reports/repoguard_codebase_readiness_audit.md`, `data/cache/operations.db`, `data/chroma_db/`, `data/indexes/`, and existing checkpoints/benchmarks.

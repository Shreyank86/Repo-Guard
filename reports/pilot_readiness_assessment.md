# RepoGuard — 20-Question Live Qwen + DQN Pilot Readiness Assessment

**Assessment Date:** December 2, 2026  
**Repository Branch:** `feat/rag-generation-evaluation` (`ff69650`)  
**Scope:** Engineering readiness assessment and minimal implementation plan for the **20-question live Qwen2.5-Coder-3B-Instruct (4-bit NF4) + DQN pilot** on Google Colab T4 GPU.

---

## 1. Existing Architecture Summary

RepoGuard is structured around a frozen code LLM, a hybrid repository retriever, an AST-based structural verifier, and a risk-conditioned RL controller:

- **Frozen Language Model (`src/repoguard/llm.py`, `configs/model_config.yaml`, `src/repoguard/agent/config_loader.py`):**
  - Target model: `Qwen/Qwen2.5-Coder-3B-Instruct` (`revision: "main"`), 4-bit NF4 quantization via `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)`.
  - Weights are frozen (`_model.eval()`, `torch.no_grad()`). `mock_mode=False` is the default across `LLMService`, `ActionExecutor`, `RepoGuardEnv`, and RL CLI scripts (`train_agent.py`, `evaluate_rl.py`, `run_episodes.py`).
- **Repository Indexing & Hybrid Retrieval (`src/repoguard/repository/*`, `src/repoguard/retrieval/*`):**
  - Five pinned repositories in `data/repos/` and prebuilt indexes in `data/indexes/`:
    - `cachetools` (`c5de5137`, 618 passages)
    - `python-dotenv` (`4fbc6ff0`, 246 passages)
    - `python-tabulate` (`268615a5`, 523 passages)
    - `requests` (`3c7baaa0`, 840 passages)
    - `schedule` (`82a43db1`, 172 passages)
  - All 5 indexes use `sentence-transformers/all-MiniLM-L6-v2` (384-dim) and `passages.faiss` (`vector_store="faiss"`).
  - `Retriever.search()` combines dense cosine similarity, `definition_boost (+0.30)`, `mention_boost (+0.10)`, `SearchFilters`, and content-SHA256 deduplication.
- **Verification (`src/repoguard/verification/{claim_extractor,verifier,models}.py`):**
  - Regex structural claim extractor (`extract_claims`) + deterministic AST `verify()` preserving `VERIFIED`, `REFUTED`, and `UNVERIFIABLE` (17 `ReasonCode`s).
  - Empty claim lists return `verdict="unsupported"` and `verify_support=0.0` (never treated as verified).
- **RL Controller & Environment (`src/repoguard/agent/{dqn,environment,action_executor,policy,cache}.py`, `src/repoguard/schemas.py`):**
  - **State space:** 18-dimensional normalized `StateVector` in `[0.0, 1.0]` (`symbol_found`, `name_similarity`, `retr_top1`, `retr_margin`, `passage_mentions_symbol`, `stack_match`, `file_found`, `symbol_in_named_file`, `evidence_count`, `missing_evidence`, `entropy`, `min_token_prob`, `verify_support`, `did_search`, `did_inspect`, `did_verify`, `tokens_spent`, `risk_lambda / 5.0`).
  - **Action space:** 6 discrete actions (`SEARCH`, `INSPECT`, `VERIFY`, `ANSWER`, `ANSWER_WITH_EVIDENCE`, `ABSTAIN`) with valid-action masking.
  - **DQN:** `QNetwork(18 -> 128 -> 64 -> 6)`, `ReplayBuffer(20000)`, target network (`target_update_interval=100`), Huber loss, `Adam(lr=0.0005)`, `gamma=0.99`, `max_steps_per_episode=4`.
- **Context-Aware Cache & Evaluation (`src/repoguard/agent/cache.py`, `src/repoguard/evaluation/generation_metrics.py`, `scripts/evaluate_rl.py`):**
  - `OperationCache` (`data/cache/operations_v2.db`, `CACHE_SCHEMA_VERSION="v2"`) keys LLM generations by `cache_version`, `index_id`, `mode`, `question`, `context_hash`, `model_name`, `model_revision`, `is_mock`, `quantization_bits`, `prompt_version="v2_structural"`, `prompt_hash`, and `generation_config`.
  - `generation_metrics.py` implements Faithfulness (with claim extraction coverage), Answer Relevance (`0..4` rubric v1.0, `"N/A"` when unreviewed), and Answer Correctness (`matches_expected_fact()`).

---

## 2. Components Already Implemented

- `LLMService` with 4-bit NF4 `BitsAndBytesConfig`, `runtime_info()`, `generate()` (with token counts, latency, peak VRAM, optional entropy / `min_token_prob`), and `build_llm_service()` anti-MockLLM guard.
- `RepoGuardEnv` with 18-dim `StateVector`, 6-action space, valid-action masking, draft caching/invalidation on `SEARCH` and successful `INSPECT`, and `expected_facts`-aligned terminal outcome rewards.
- `ActionExecutor` with `v2_structural` prompts, bounded `INSPECT` (`80` lines / `3200` chars, `0` LLM tokens, `safe_join` path check), and `OperationCache` v2 provenance keys.
- `DQNAgent` and `RepoGuardPolicy` with atomic `.pt` checkpoint saving (`tmp` + `replace` + post-save load check).
- All 5 repository indexes (`passages.faiss`, `passages.jsonl`, `symbols.json`, `callgraph.json`, `manifest.json`, `vector_meta.json`).
- `phase2_benchmark_v1.jsonl` (60 cases: 36 `train`, 12 `validation`, 12 `test`; 35 answerable, 25 unanswerable across 11 `QuestionType`s) and `baseline_questions.jsonl` (100 Phase 1 `schedule` cases).
- Unified generation metrics (`src/repoguard/evaluation/generation_metrics.py`) and updated `scripts/evaluate_rl.py` (which now checks `matched_facts == required_facts and all_verified` rather than `case.answerable` alone).

---

## 3. Components Verified by Tests

- **Offline Unit Tests Executed Locally (29/29 passing):**
  - `tests/unit/test_p0_remediation.py`
  - `tests/unit/test_generation_metrics.py`
  - `tests/unit/test_dqn.py`
  - `tests/unit/test_environment.py`
  - Command: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_p0_remediation.py tests/unit/test_generation_metrics.py tests/unit/test_dqn.py tests/unit/test_environment.py -q` -> `29 passed`.
- **Verified offline behaviours:**
  - `StateVector` 18-dim normalization and absence of ground-truth leakage on step 0.
  - `OperationCache` v2 isolation between mock/live, context hashes, and prompt versions.
  - Draft invalidation on `SEARCH` / `INSPECT` and rejection of empty-claim drafts in verifier/reward.
  - `DQNAgent` gradient update, target network sync, and atomic save/load mechanics.
  - `generation_metrics.py` Faithfulness, Answer Relevance (`0..4` / `"N/A"`), and Answer Correctness calculations.

---

## 4. Components Not Yet Verified with Real Qwen Inference

1. **4-bit NF4 Loading of `Qwen/Qwen2.5-Coder-3B-Instruct` on Colab T4:**
   - Live weight download, `BitsAndBytesConfig` NF4 initialization, CUDA placement, and `PreTrainedModel.to` monkey-patch (`src/repoguard/llm.py:221-231`) compatibility with Colab's `transformers`/`bitsandbytes` versions have not been verified in this session.
2. **Live Qwen VRAM, Latency, and Token Consumption:**
   - Peak VRAM on T4 (15 GB), per-call generation latency, and prompt/completion token counts under `v2_structural` prompts are unmeasured.
3. **Live Claim Extraction Yield under `v2_structural` Prompts:**
   - Historical Phase 1 Qwen runs had 14.6% (`31/213`) claim extraction coverage; whether `v2_structural` prompts yield higher extraction coverage with real Qwen outputs is unverified.
4. **End-to-End Colab Drive Persistence & Recovery:**
   - Incremental JSONL trace writing, checkpoint persistence, and mid-run recovery on Google Drive (`MyDrive/RepoGuard_Pilot_20/`) have not been executed on Colab.

---

## 5. Issues That Could Prevent or Invalidate the Pilot

Verified directly in the current `feat/rag-generation-evaluation` codebase:

1. **CRITICAL — `configs/model_config.yaml` vs `config_loader.py` Schema Mismatch:**
   - `configs/model_config.yaml:7-16` nests `max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`, `trust_remote_code`, and `system_prompt` under `model:`, whereas `src/repoguard/agent/config_loader.py:138` reads `model_cfg.get("generation", {})`. Any generation settings configured under `model:` are silently ignored.
2. **CRITICAL — Silent CPU / FP16 Fallbacks in `LLMService` (`src/repoguard/llm.py:146-151, 252-285`):**
   - If CUDA is unavailable, `LLMService.__init__` warns and falls back to `"cpu"`. If 4-bit NF4 loading raises an exception, `_init_model()` warns and falls back to FP16. This violates the pilot fail-fast requirement.
   - Additionally, `llm.py:321` does not pass `truncation=True` and `generate()` has no `try/finally` CUDA cache cleanup on `torch.cuda.OutOfMemoryError`.
3. **CRITICAL — Legacy DQN Checkpoint Incompatibility (`artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt`):**
   - Inspection of `artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt` confirms keys `['policy_net', 'target_net', 'optimizer', 'state_dim', 'action_dim', 'gamma', 'metadata']` with `metadata={'algo': 'dqn', 'episode': 30, 'seed': 42, 'recent_mean_reward': -0.4217, 'training_time_sec': 23.64}` and **no `state_schema_version`**.
   - Neither `DQNAgent.load()` (`dqn.py:213-238`) nor `RepoGuardPolicy._load()` (`policy.py:36-50`) validates `state_schema_version`, allowing legacy pre-P0 mock checkpoints (trained on old state semantics) to load silently.
   - **Impact:** No compatible post-P0 pre-trained DQN checkpoint exists locally. Stage A (frozen-checkpoint evaluation) must **not** load the legacy `ep30` checkpoint; instead, we must reject legacy checkpoints and initialize a clean v2-tagged baseline checkpoint under `artifacts/checkpoints/pilot_20/` (or verify a compatible v2 checkpoint if one exists on Drive).
4. **HIGH — RL Environment Step-Limit & Double Step-Penalty Bugs (`src/repoguard/agent/environment.py:434, 438-491, 530-539`):**
   - Non-terminal actions (`SEARCH`, `INSPECT`, `VERIFY`) return `step_reward = -self.c_step` (`-0.01`), **and** the terminal step subtracts `step_penalty = self.c_step * float(self.current_step)` again — double-counting step penalties.
   - `current_step` can reach `max_steps` (`4`) via non-terminal actions, triggering `valid_action_mask()` to allow a **5th** `env.step()` call (`ANSWER`/`ANSWER_WITH_EVIDENCE`/`ABSTAIN`) under `max_steps=4`.
   - `environment.py:474` sets `self.state.did_verify = 1.0` even if `execute_verify` fails (`v_action.success == False`).
5. **HIGH — Missing Question-Level & Step-Level Traceability:**
   - Neither `scripts/train_agent.py` nor `scripts/evaluate_rl.py` emits the required `reports/pilot_20/traces/` question-level and step-level JSONL records (including `Q-values`, `action_mask`, `retrieval_candidates`, `retrieval_scores`, `selected_evidence`, `raw_qwen_response`, `extracted_claims`, `verification_verdicts`, `matched_expected_facts`, `reward_components`, `GPU info`, and `cache_stats`).
   - `train_agent.py:378` calls `env.reset(seed=args.seed + episode)`, which overwrites restored Python/NumPy RNG state on resume, and `save_interval=50` would not save checkpoints during a 20-episode run.
6. **HIGH — Colab Notebook & Index Check Mismatches (`notebooks/01_train_colab.ipynb`):**
   - `notebooks/01_train_colab.ipynb` targets `fix/p0-pilot-readiness`, runs `%pip install --no-build-isolation --force-reinstall -e .` without `--no-deps` (risking `numpy` conflicts on Colab), and checks `passages.npy` in `is_index_valid()` whereas current `data/indexes/*/` use `passages.faiss`.
   - MLflow SQLite tracking on Colab writes artifacts to ephemeral VM `./mlruns/` unless `artifact_location` is configured; per pilot instructions, we will not block on an MLflow server and will persist complete local + Drive JSONL traces, checkpoints, config snapshots, and evaluation outputs.
7. **MEDIUM — Unparsed `"ABSTAIN"` Text & No 20-Question Pilot Manifest Yet:**
   - `data/pilot/pilot_20_questions.jsonl` does not exist yet.
   - `DIRECT_SYSTEM_PROMPT` / `EVIDENCE_SYSTEM_PROMPT` instruct Qwen to output `ABSTAIN` on line 1 when unsure, but `RepoGuardEnv` treats raw `"ABSTAIN"` in `ANSWER`/`ANSWER_WITH_EVIDENCE` as 0 extracted claims rather than an abstention (documented as a known behaviour; we will not alter reward design).

---

## 6. Required Modifications (Minimal & Strictly Scoped)

1. **Config & Fail-Fast LLM Guard:**
   - Fix `configs/model_config.yaml` (or support both `generation:` and `model:` fallback cleanly in `config_loader.py` while keeping `model_config.yaml` canonical with a `generation:` section).
   - Add an explicit `strict_gpu_nf4: bool = False` (or `require_cuda` / `require_nf4`) option in `LLMService` / `build_llm_service()` enabled for the live pilot so missing CUDA, missing `bitsandbytes`, NF4 init failure, CPU fallback, or FP16 fallback raises `ModelInferenceError` immediately instead of silently degrading. Add `truncation=True` and `try/finally` CUDA cleanup on OOM.
2. **RL Environment Step-Limit & Double-Penalty Fix:**
   - Fix `RepoGuardEnv.step()` so intermediate steps return `0.0` step penalty (since terminal `step()` applies `c_step * current_step` once), or vice versa — ensuring `c_step` is charged **exactly once per step**.
   - Enforce `max_steps` strictly so `env.step()` cannot execute more than `max_steps` steps (when `current_step == max_steps - 1`, mask non-terminal actions so the final step is a terminal action, or terminate cleanly at `max_steps`).
   - Only set `did_verify = 1.0` when `v_action.success` is `True`.
3. **Checkpoint Schema Guard:**
   - Add `STATE_SCHEMA_VERSION = "v2_18dim"` to `DQNAgent.save/load` and `RepoGuardPolicy._load` (defaulting to strict validation with an explicit error on legacy/missing schema versions).
4. **20-Question Pilot Manifest (`data/pilot/pilot_20_questions.jsonl`):**
   - Select 20 existing cases from `data/questions/phase2_benchmark_v1.jsonl` (10 answerable + 10 unanswerable/adversarial across all available `QuestionType`s), preserving original `case_id`, `repository_id`, `commit`, `split`, `expected_facts`, and `evidence`, without modifying Phase 1 or Phase 2 source datasets.
5. **Pilot Runner with Complete Traceability & Recovery (`scripts/run_pilot_20.py`):**
   - Dedicated, minimal pilot runner reusing `RepoGuardEnv`, `DQNAgent`, `RepoGuardPolicy`, `OperationCache`, and `evaluate_generation()`:
     - Runs **Stage A** (frozen v2 DQN checkpoint evaluation on the 20 questions) and **Stage B** (controlled 20-episode DQN training validation with separate pilot checkpoint under `artifacts/checkpoints/pilot_20/`).
     - Writes incremental question-level and step-level JSONL traces to `reports/pilot_20/traces/` (and mirrors to Google Drive `MyDrive/RepoGuard_Pilot_20/` when mounted).
     - Tracks completed/failed/interrupted/pending `case_id`s for safe resume without rerunning completed cases.
     - Captures GPU name, allocated/reserved/peak VRAM, inference latency, episode latency, token counts, and cache hit/miss stats.
     - Exports `reports/pilot_20/question_results.csv`, `reports/pilot_20/pilot_config.yaml`, and summary metrics JSON.
6. **Colab Notebook (`notebooks/repoguard_20_question_live_pilot.ipynb`):**
   - Clean Colab T4 notebook that validates CUDA/T4/dependencies, mounts Google Drive (`MyDrive/RepoGuard_Pilot_20/`), verifies existing `.faiss` indexes, tests recovery with a controlled interruption, runs Stage A and Stage B, and persists all outputs to Drive.
7. **Focused Offline Tests:**
   - Unit tests covering config loading, fail-fast GPU/NF4 guards, `max_steps` & single step-penalty enforcement, `state_schema_version` rejection of legacy `dqn_checkpoint_ep30.pt`, trace schema completeness, and incremental recovery.

---

## 7. Files to Create or Modify

| Action | File Path | Purpose |
|---|---|---|
| **Modify** | `configs/model_config.yaml` | Align `generation:` section with `config_loader.py` |
| **Modify** | `src/repoguard/agent/config_loader.py` | Support `strict_gpu_nf4` flag and safe generation config loading |
| **Modify** | `src/repoguard/llm.py` | Add `strict_gpu_nf4` fail-fast (no silent CPU/FP16 fallback), `truncation=True`, OOM `try/finally` cleanup |
| **Modify** | `src/repoguard/agent/environment.py` | Fix double `c_step` penalty, strict `max_steps` bound, and `did_verify` on failed verify |
| **Modify** | `src/repoguard/agent/dqn.py` | Add `state_schema_version = "v2_18dim"` save/load validation |
| **Modify** | `src/repoguard/agent/policy.py` | Validate `state_schema_version` and expose `get_q_values()` for tracing |
| **Create** | `data/pilot/pilot_20_questions.jsonl` | 20-question pilot manifest referencing `phase2_benchmark_v1.jsonl` |
| **Create** | `scripts/run_pilot_20.py` | Stage A + Stage B pilot runner with full JSONL traces, Drive sync, and recovery |
| **Create** | `notebooks/repoguard_20_question_live_pilot.ipynb` | Reproducible Colab T4 notebook for the 20-question live pilot |
| **Create** | `tests/unit/test_pilot_readiness.py` | Offline tests for all pilot fixes, checkpoint guard, trace schema, and recovery |
| **Create** | `reports/pilot_20/` artifacts | `pilot_config.yaml`, `question_results.csv`, `traces/`, `live_qwen_dqn_pilot_report.md`, `pilot_implementation_report.md` |

*Strictly untouched:* `data/questions/baseline_questions.jsonl`, `data/questions/phase2_benchmark_v1.jsonl`, `data/retrieval/*`, `data/indexes/*`, `artifacts/checkpoints/dqn/*`, `artifacts/checkpoints/reinforce/*`, `mlflow.db`, `mlartifacts/`, and `src/repoguard/retrieval/*`.

---

## 8. Proposed Execution Sequence

1. **Approval Gate:** Review this readiness assessment and implementation plan before any source-code edits.
2. **Minimal Implementation (Phases 1, 3, 4, 6, 7, 9):** Apply the scoped fixes above, create `data/pilot/pilot_20_questions.jsonl`, `scripts/run_pilot_20.py`, and `tests/unit/test_pilot_readiness.py`.
3. **Offline Validation (Phase 10):** Run unit tests, integration tests, DVC data tests, `compileall`, and Ruff checks. Verify legacy `dqn_checkpoint_ep30.pt` is rejected and controlled interruption recovery passes offline.
4. **Colab T4 Setup & Recovery Test (Phases 2 & 9):** Prepare `notebooks/repoguard_20_question_live_pilot.ipynb`, validate T4 GPU, 4-bit NF4 Qwen loading, and Drive recovery with a controlled interruption.
5. **Live Pilot Execution (Phase 5):** Run **Stage A** (20 questions, frozen v2 DQN) followed by **Stage B** (controlled 20-episode DQN training validation) with full trace persistence.
6. **Final Reporting (Phase 11):** Generate `live_qwen_dqn_pilot_report.md`, `question_results.csv`, `pilot_config.yaml`, `pilot_implementation_report.md`, and a clear Go/No-Go recommendation for the 500-question experiment.

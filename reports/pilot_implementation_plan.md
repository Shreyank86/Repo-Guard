# RepoGuard — 20-Question Pilot Implementation Plan

**Date:** December 2, 2026  
**Branch:** `feat/rag-generation-evaluation` (`ff69650`)  
**Source Assessment:** `reports/pilot_readiness_assessment.md`  
**Scope:** Implementation, offline testing, and readiness validation ONLY (no live Qwen pilot execution, no 20-episode training execution, no 500-question benchmark work).

---

## 1. Issue Classification (Verified Against Current `feat/rag-generation-evaluation` Code)

| # | Issue | Classification | Verified Source Evidence |
|---|---|---|---|
| 1 | `evaluate_rl.py` accuracy ignoring `expected_facts` (`FIN-08`) | **FIXED ALREADY** | `scripts/evaluate_rl.py:222-240` now checks `matched_facts == required_facts and all_verified` and integrates `evaluate_generation()`. |
| 2 | `configs/model_config.yaml` vs `config_loader.py` schema mismatch (A1) | **REQUIRES FIX** | `configs/model_config.yaml:7-16` nests `max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`, `trust_remote_code`, `system_prompt` under `model:`, while `src/repoguard/agent/config_loader.py:138` reads `model_cfg.get("generation", {})`. |
| 3 | Silent CPU / FP16 fallbacks & OOM/truncation gaps in `LLMService` (A2) | **REQUIRES FIX** | `src/repoguard/llm.py:146-151` warns and falls back to `"cpu"`; `llm.py:252-285` warns and falls back to FP16 on 4-bit error; `llm.py:321` lacks `truncation=True` and `try/finally` OOM cleanup. |
| 4 | Double-counted `c_step` penalty in `RepoGuardEnv.step()` (B1) | **REQUIRES FIX** | `src/repoguard/agent/environment.py:434, 534-539` charges `-self.c_step` on non-terminal steps AND subtracts `self.c_step * float(self.current_step)` again on terminal steps. |
| 5 | `max_steps=4` allows 5 `env.step()` calls (B2) | **REQUIRES FIX** | `src/repoguard/agent/environment.py:283, 444, 459, 485`: when `SEARCH->INSPECT->VERIFY` reaches `current_step=3`, `VERIFY` can still be re-enabled after invalidation or step 4 can be non-terminal, forcing a 5th `step()` call; repeated `step()` after `done=True` is unguarded. |
| 6 | `did_verify = 1.0` set on failed `VERIFY` (B3) | **REQUIRES FIX** | `src/repoguard/agent/environment.py:474` sets `self.state.did_verify = 1.0` unconditionally even when `v_action.success` is `False` (empty/missing draft). |
| 7 | Legacy DQN checkpoint incompatibility & missing `STATE_SCHEMA_VERSION` (C) | **REQUIRES FIX** | `artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt` lacks `state_schema_version`; `DQNAgent.load()` (`dqn.py:213-238`) and `RepoGuardPolicy._load()` (`policy.py:36-50`) load it silently without schema validation. |
| 8 | Missing 20-question pilot manifest (D) | **REQUIRES FIX** | `data/pilot/pilot_20_questions.jsonl` does not exist yet. |
| 9 | Missing pilot runner & question/step JSONL traceability (E, F, H) | **REQUIRES FIX** | `scripts/run_pilot_20.py`, `reports/pilot_20/traces/question_traces.jsonl`, `step_traces.jsonl`, and atomic crash recovery do not exist yet. |
| 10 | Colab notebook branch/pip/index mismatches (G) | **REQUIRES FIX** | `notebooks/01_train_colab.ipynb` targets `fix/p0-pilot-readiness`, runs `%pip install -e .` without `--no-deps`, and checks `passages.npy` instead of `passages.faiss`. Dedicated `notebooks/repoguard_20_question_live_pilot.ipynb` is needed. |
| 11 | Raw `"ABSTAIN"` text in Qwen output unparsed by env | **DOCUMENT ONLY** | `DIRECT_SYSTEM_PROMPT` / `EVIDENCE_SYSTEM_PROMPT` (`action_executor.py:43,56`) instruct Qwen to output `ABSTAIN` on line 1, but env scores it as 0-claim answer. Per Section 13, document and log separately without changing action space or reward formula. |

---

## 2. Detailed Modification Plan

### Workstream A — Model Configuration & Strict NF4 Mode (A1, A2)

- **Issue A1:** `configs/model_config.yaml` puts decoding parameters under `model:`, while `config_loader.py` reads `generation:`.
- **Current Behaviour:** Edits to `model.temperature`, `model.max_new_tokens`, etc. in `configs/model_config.yaml` are silently ignored (`DEFAULT_MODEL_CONFIG["generation"]` is used instead). `model.system_prompt` and `strict_gpu_nf4` are not validated.
- **Why It Matters:** Pilot decoding configuration must be reproducible and faithfully reflect `configs/model_config.yaml` and `reports/pilot_20/pilot_config.yaml`.
- **Proposed Correction:**
  - Update `configs/model_config.yaml` to use a canonical `generation:` section (`max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`, `trust_remote_code`, `system_prompt`) alongside `model:` (`name`, `revision`, `device`, `torch_dtype`, `quantization_bits`, `strict_gpu_nf4: false`, `max_input_tokens: 2048`).
  - Update `src/repoguard/agent/config_loader.py`:
    - Add `strict_gpu_nf4: false` and `max_input_tokens: 2048` to `DEFAULT_MODEL_CONFIG["model"]` and `system_prompt` to `DEFAULT_MODEL_CONFIG["generation"]`.
    - Validate that decoding keys are not misplaced under `model:` (raise `ValueError` or explicit error if misplaced/unknown critical keys are passed) and pass `strict_gpu_nf4` and `max_input_tokens` into `LLMService`.
- **Issue A2:** `LLMService` silently falls back to CPU or FP16 when CUDA or 4-bit NF4 fails.
- **Current Behaviour:** `llm.py:146-151` warns and switches `self.device = "cpu"`; `llm.py:252-285` warns and loads FP16. `llm.py:321` does not truncate inputs; `generate()` has no `try/finally` CUDA cleanup on OOM.
- **Why It Matters:** Live pilot requires Qwen2.5-Coder-3B-Instruct in 4-bit NF4 on Colab T4 CUDA; silent CPU/FP16 fallback would invalidate latency/VRAM/quantization measurements.
- **Proposed Correction:**
  - Add `strict_gpu_nf4: bool = False` and `max_input_tokens: int = 2048` parameters to `LLMService.__init__()`.
  - When `strict_gpu_nf4=True` and `mock_mode=False`:
    - Fail fast with `ModelInferenceError` if `not torch.cuda.is_available()`, `self.device != "cuda"`, or `self.quantization_bits != 4`.
    - Fail fast with `ModelInferenceError` if `bitsandbytes` cannot be imported or `BitsAndBytesConfig` / 4-bit NF4 loading raises any exception (no FP16 fallback).
    - Verify loaded model device is CUDA and quantized (4-bit) before returning.
  - In `generate()`: tokenize with `truncation=True, max_length=self.max_input_tokens`, wrap generation in `try/finally` to release temporary tensors and call `torch.cuda.empty_cache()` on CUDA OOM (re-raising `ModelInferenceError` with explicit OOM context).
  - Expand `runtime_info()` to include `strict_gpu_nf4`, `cuda_available`, `gpu_name`, `model_loaded`, and `active_quantization`.
- **Exact Files:** `configs/model_config.yaml`, `src/repoguard/agent/config_loader.py`, `src/repoguard/llm.py`.
- **Tests Needed:** Config loading + misplaced key rejection; strict mode failing on missing CUDA, missing `bitsandbytes`, NF4 init failure, CPU/FP16 fallback prohibition, `runtime_info()` fields, and OOM cleanup.
- **Risk:** Low (opt-in `strict_gpu_nf4=False` default preserves all existing CPU/CI workflows).
- **Expected Outcome:** Live pilot fails fast if T4 CUDA or NF4 is unavailable; generation config is faithfully applied.

### Workstream B — RL Environment Correctness (B1, B2, B3)

- **Issue B1 (Double Step Penalty):** Non-terminal steps return `-c_step`, and terminal steps subtract `c_step * current_step` again.
- **Current Behaviour:** A 4-step trajectory (`SEARCH -> INSPECT -> VERIFY -> ANSWER_WITH_EVIDENCE`) pays `-0.01 * 3` on intermediate steps plus `-0.03` at termination (`-0.06` total instead of `-0.03`).
- **Why It Matters:** Distorts step cost 2x relative to `c_step = 0.01` in `configs/rl_config.yaml`.
- **Proposed Correction:**
  - Keep `reward = -self.c_step` on each executed non-terminal step (preserving `test_environment.py:63`), and on terminal steps (`ANSWER`, `ANSWER_WITH_EVIDENCE`, `ABSTAIN`) do **not** re-subtract `c_step * current_step` (set `step_penalty = 0.0` in terminal subtraction; report cumulative `step_cost_paid = self.c_step * self.current_step` in `extra_info` for traceability). Thus each non-terminal step incurs `-c_step` once, and `ABSTAIN` at step 0 incurs `0.0` (preserving `test_environment.py:79`).
- **Issue B2 (Max Steps Violation):** `max_steps=4` permits 5 `env.step()` calls.
- **Current Behaviour:** `valid_action_mask()` only restricts to terminal actions when `self.current_step >= self.max_steps`, which happens *after* 4 non-terminal steps, allowing a 5th `env.step()` call. Also, calling `step()` after `done=True` is unguarded.
- **Why It Matters:** Violates `max_steps_per_episode = 4`.
- **Proposed Correction:**
  - In `valid_action_mask()`: when `self.current_step >= self.max_steps - 1` (i.e., on the 4th and final allowed step), mask out non-terminal actions `[False, False, False, True, len(self.evidence_pool) > 0, True]` so the 4th step must be a valid terminal action.
  - Track `self.done: bool = False` in `reset()` / `step()`; if `step()` is called after `self.done` is `True`, raise `RuntimeError("Episode has already terminated; call reset().")`.
  - Verify `test_max_steps_forces_terminal_mask` in `tests/unit/test_environment.py` remains satisfied (after 3 non-terminal steps, invalid `step(0)` on step 4 hits `current_step == 4 >= max_steps` and returns `done=True, error="invalid_action"`).
- **Issue B3 (`did_verify` on Failed `VERIFY`):** `self.state.did_verify = 1.0` is set even when `v_action.success` is `False`.
- **Current Behaviour:** `environment.py:474` sets `did_verify = 1.0` unconditionally.
- **Proposed Correction:** Set `self.state.did_verify = 1.0` only when `v_action.success` is `True` (note: a `VERIFY` that executes on a non-empty draft and returns `VERIFIED`, `REFUTED`, or `UNVERIFIABLE` has `v_action.success == True`; an empty/missing draft has `v_action.success == False`).
- **Exact Files:** `src/repoguard/agent/environment.py`.
- **Tests Needed:** 1-step, 2-step, max-length (4-step) episodes with single step-penalty verification; strict 4-step ceiling; post-termination `step()` guard; `did_verify` for `VERIFIED`, `REFUTED`, `UNVERIFIABLE`, and failed `VERIFY`.
- **Risk:** Low-Medium (alters step count/penalty edge behaviour, verified against all existing unit tests).
- **Expected Outcome:** Strict 4-step horizon, exact single step-penalty accounting, accurate `did_verify` state.

### Workstream C — DQN Checkpoint Schema Safety

- **Issue:** Legacy `artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt` has no `state_schema_version` and loads silently in `DQNAgent.load()` and `RepoGuardPolicy._load()`.
- **Proposed Correction:**
  - Define `STATE_SCHEMA_VERSION = "v2_18dim"` in `src/repoguard/agent/dqn.py`.
  - Include `"state_schema_version": STATE_SCHEMA_VERSION` in `DQNAgent.save()`.
  - Validate in both `DQNAgent.load()` and `RepoGuardPolicy._load()`:
    - Required fields (`policy_net`, `state_dim`, `action_dim`, `state_schema_version`).
    - `state_schema_version == STATE_SCHEMA_VERSION` (explicitly reject missing or mismatched versions with `ValueError`).
    - `state_dim == expected_state_dim` (`18`) and `action_dim == expected_action_dim` (`6`).
  - Preserve `artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt` untouched. Initialize fresh v2 checkpoint in `artifacts/checkpoints/pilot_20/` during Stage A.
- **Exact Files:** `src/repoguard/agent/dqn.py`, `src/repoguard/agent/policy.py`.
- **Tests Needed:** Valid v2 save/load, legacy `ep30.pt` rejection, missing schema rejection, wrong `state_dim`/`action_dim` rejection, atomic save/load, original `ep30.pt` untouched.
- **Risk:** Low.
- **Expected Outcome:** Legacy checkpoints can never silently corrupt Stage A/B/C.

### Workstream D — 20-Question Pilot Manifest

- **Issue:** `data/pilot/pilot_20_questions.jsonl` does not exist.
- **Proposed Correction:**
  - Select exactly 20 unique cases from `data/questions/phase2_benchmark_v1.jsonl` (10 `answerable=True`, 10 `answerable=False`) covering all 11 `question_type`s and all 5 repositories, preserving every original field (`benchmark_version`, `case_id`, `repository_id`, `repository_url`, `commit`, `licence`, `split`, `question_type`, `question`, `answerable`, `expected_facts`, `evidence`, `reference_answer`).
  - Document selection rationale and split/category/repo distribution in `reports/pilot_20/pilot_implementation_report.md` (explicitly noting it is a pilot subset, not an independent benchmark).
- **Exact Files:** `data/pilot/pilot_20_questions.jsonl`.
- **Tests Needed:** Exactly 20 unique `case_id`s, 10/10 answerable/unanswerable split, valid `BenchmarkCase` schema, and byte-identical `phase2_benchmark_v1.jsonl`.

### Workstream E, F, H — Dedicated Pilot Runner, Traceability, & Recovery

- **Issue:** No runner exists for Stage A (fresh v2 init frozen eval) -> Stage B (20-episode DQN training validation) -> Stage C (post-training in-sample diagnostic eval) with full question/step JSONL traces and crash recovery.
- **Proposed Correction:**
  - Create `scripts/run_pilot_20.py` reusing `RepoGuardEnv`, `DQNAgent`, `RepoGuardPolicy`, `ActionExecutor`, `OperationCache`, and `evaluate_generation()`.
  - Emit incremental atomic writes to:
    - `reports/pilot_20/traces/question_traces.jsonl` (all 30 required fields including `pilot_run_id`, `stage`, `checkpoint_origin`, `GPU information`, `cache statistics`, `terminal_reason`, `textual_abstain_detected`).
    - `reports/pilot_20/traces/step_traces.jsonl` (all 24 required fields including `q_values`, `action_mask`, `retrieval_candidates`, `retrieval_scores`, `selected_evidence`, `raw_qwen_response`, `extracted_claims`, `verification_verdicts`, `matched_expected_facts`, `reward_components`, `cache_hit`).
    - `reports/pilot_20/run_state_<pilot_run_id>.json` tracking `completed`, `failed`, `interrupted`, and `pending` `case_id`s per stage for safe `--resume` without rerunning completed cases or overwriting prior runs.
    - Optional `--drive-dir` mirroring to `MyDrive/RepoGuard_Pilot_20/`.
  - Export `reports/pilot_20/pilot_config.yaml` and `reports/pilot_20/question_results.csv` + generation/policy summary JSON.
- **Exact Files:** `scripts/run_pilot_20.py`, `reports/pilot_20/pilot_config.yaml`.
- **Tests Needed:** Question/step trace schema validation, reward decomposition, null/unavailable handling, controlled interruption recovery test (with `MockLLM` in unit tests).

### Workstream G — Colab T4 Notebook

- **Issue:** `notebooks/01_train_colab.ipynb` has outdated branch (`fix/p0-pilot-readiness`), pip conflicts, and `.npy` index checks.
- **Proposed Correction:**
  - Create `notebooks/repoguard_20_question_live_pilot.ipynb` (preparation only, not executed) with all 16 required sections: setup, GPU detection, dependency validation, Drive mounting (`MyDrive/RepoGuard_Pilot_20/`), checkout of `feat/rag-generation-evaluation`, manifest validation, `.faiss` index validation, legacy-rejecting checkpoint validation, live Qwen NF4 loading + runtime verification, controlled recovery test, Stage A / B / C execution cells, result export, and Drive persistence verification.
- **Exact Files:** `notebooks/repoguard_20_question_live_pilot.ipynb`.

---

## 3. Additional Risks Identified During Inspection

1. **Colab `transformers` Version Compatibility (`PreTrainedModel.to` monkey-patch in `src/repoguard/llm.py:221-231`):**
   - `llm.py` patches `PreTrainedModel.to` for `transformers 4.41.x`; Colab may ship `transformers 4.48+` or `5.x`. The strict NF4 verification cell in `repoguard_20_question_live_pilot.ipynb` will validate this live on Colab T4 before Stage A starts.
2. **Existing `tests/unit/test_p0_remediation.py` & `tests/unit/test_environment.py` Compatibility:**
   - Any environment step-limit/penalty fix must keep existing unit tests passing (`test_search_action_populates_evidence_and_enables_inspect`, `test_abstain_on_trap_yields_correct_abstention_reward`, `test_max_steps_forces_terminal_mask`). The proposed single-penalty & step-4 terminal-masking design preserves all of them.
3. **MLflow Server / Ephemeral Artifacts:**
   - Local `mlflow.db` has 2 stuck `RUNNING` runs and Colab SQLite writes artifacts to `./mlruns/`. `run_pilot_20.py` will not depend on MLflow server availability and will persist all traces, checkpoints, and configs locally and on Drive.

---

## 4. Expected Outcome

After approval and implementation:
- All offline unit tests (`test_pilot_readiness.py` + full `tests/unit` + `tests/integration` + DVC data tests + `compileall` + Ruff) pass.
- Offline crash-recovery is verified via controlled interruption.
- The repository is **READY FOR COLAB SETUP** to execute the 20-question live Qwen2.5-Coder-3B-Instruct (4-bit NF4) + DQN pilot on Colab T4.

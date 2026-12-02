# RepoGuard — Phase 4C Preflight: Live Pilot Readiness Audit (READ-ONLY)

**Date:** December 2, 2026  
**Target Experiment ID:** `pilot20_live_run3_reward_remediated`  
**Scope:** Strictly read-only preflight audit of reward config, evaluation alignment, benchmark integrity, checkpoint lifecycle, GPU/Qwen lifecycle, artifact isolation, and DQN hyperparameters prior to launching a fresh 20-question live Qwen pilot.  
**Status:** Zero code, tests, configs, datasets, checkpoints, or historical traces were modified; no model was loaded and no pilot was launched.

---

## 1. Executive Verdict

**READY WITH LIMITATIONS**

- **Verified Ready:** Phase 2 (`GenerationOutcome`), Phase 3C (9-outcome `SemanticOutcome` reward contract + YAML config wiring), and Phase 4A/4B (`outcome_alignment.py` + `run_pilot_20.py` trace persistence) are all active in the live pilot code path, and the 20-question benchmark manifest is intact.
- **Operational Limitations Requiring Attention Before Launch:**
  1. **Explicit Isolation Flags Required:** `run_pilot_20.py` defaults to `--output-dir reports/pilot_20` and `--checkpoint-dir artifacts/checkpoints/pilot_20` (`L546, L548`). The launch command **must** pass isolated `--run-id pilot20_live_run3_reward_remediated`, `--output-dir`, and `--checkpoint-dir` paths so `dqn_v2_init.pt` / `dqn_pilot_trained.pt` / traces are not shared or appended.
  2. **No MLflow Logging in `run_pilot_20.py`:** `scripts/run_pilot_20.py` logs JSONL/CSV/JSON artifacts and does **not** import or start an MLflow run (`MLflowTrainingTracker` is only in `scripts/train_agent.py`).
  3. **20-Episode Sample Size vs. `batch_size=32` / `target_update_interval=100`:** In 20 episodes (`max_steps=4`), `ReplayBuffer` warmup (`32` transitions) leaves very few optimizer updates (`~6`–`48`) and **zero** target-network syncs (`target_update_interval=100`), making this a controlled diagnostic pilot rather than a convergence run.

---

## 2. Reward Configuration Verification

**[Verified]** `scripts/run_pilot_20.py:539, 553-560` loads `configs/rl_config.yaml` via `load_runtime_configs(ROOT / "configs")` and passes `**build_env_kwargs(rl_cfg, model_cfg)` directly into `RepoGuardEnv(...)`. No stale hardcoded overrides exist in `run_pilot_20.py`.

| Parameter | `configs/rl_config.yaml` | `config_loader.py` Default | `RepoGuardEnv` Attribute | Status |
|---|---:|---:|---|---|
| `r_correct` | `1.0` | `1.0` | `self.r_correct` | **Verified** |
| `r_partial_scale` | `0.5` | `0.5` | `self.r_partial_scale` | **Verified** |
| `r_unsupported_scale` | `0.2` | `0.2` | `self.r_unsupported_scale` | **Verified** |
| `r_unsupported_lambda_cap` | `2.5` | `2.5` | `self.r_unsupported_lambda_cap` | **Verified** |
| `r_refuted_scale` | `1.0` | `1.0` | `self.r_refuted_scale` | **Verified** |
| `r_abstain` | `0.0` | `0.0` | `self.r_abstain` | **Verified** |
| `r_abstain_answerable` | `-0.25` | `-0.25` | `self.r_abstain_answerable` | **Verified** |
| `r_extraction_failure` | `-0.1` | `-0.1` | `self.r_extraction_failure` | **Verified** |
| `r_malformed` | `-0.1` | `-0.1` | `self.r_malformed` | **Verified** |
| `c_token` | `0.2` | `0.2` | `self.c_token` | **Verified** |
| `token_budget_ref` | `2000` | `2000` | `self.token_budget_ref` | **Verified** |
| `c_step` | `0.01` | `0.01` | `self.c_step` | **Verified** |

- **Ground-Truth Isolation ([Verified]):** `StateVector.to_tensor()` (`schemas.py:467-490`) and `run_pilot_20.py:_run_episode()` (`L290-305`) pass only the 18-dim `obs` and `valid_mask` to `select_fn`; `answerable` and `expected_facts` are used solely in `RepoGuardEnv` terminal reward and offline evaluation.
- **Note ([Verified]):** `reports/pilot_20/pilot_config.yaml:53-61` is a static historical snapshot from `pilot20_live_run2` (missing the new Phase 3C keys) and is **not** read by `run_pilot_20.py`.

---

## 3. Evaluation Integration Verification

**[Verified]** `scripts/run_pilot_20.py` uses Phase 4A's shared helper `classify_evaluation_outcome()` and `normalize_historical_question_record()` from [`outcome_alignment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/evaluation/outcome_alignment.py) and `classify_generation_outcome()` from [`action_executor.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/action_executor.py):

- **Controller vs. LLM Abstention:** `controller_abstained`, `llm_abstained`, and `abstained = bool(controller_abstained or llm_abstained)` are computed at `run_pilot_20.py:381-386` (step level) and `L468-518` (question level).
- **All Outcome Categories:** Handles `EXPLICIT_LLM_ABSTAIN`, `CONTROLLER_ABSTAIN`, `EMPTY_OR_MALFORMED`, `CLAIM_EXTRACTION_FAILURE`, `CORRECT_ANSWER`, `PARTIALLY_SUPPORTED_ANSWER`, `UNSUPPORTED_ANSWER`, `REFUTED_ANSWER`, and `INCONCLUSIVE_VERIFICATION` (`zero_expected_facts` / `insufficient_annotation`).
- **Persistence:** Persisted to `step_traces.jsonl` (`L388-420`), `question_traces.jsonl` (`L508-518`), `question_results.csv` (`L829-838`), and `pilot_evaluation_summary.json` (`L846-907` including `outcome_breakdown`).

---

## 4. Benchmark Integrity and Checksum

**[Verified]** Inspected `data/pilot/pilot_20_questions.jsonl` (default `--manifest` in `run_pilot_20.py:543`):

- **Exact Path:** `data/pilot/pilot_20_questions.jsonl`
- **File Size:** `13948` bytes
- **SHA-256:** `2eed0ea481ff2ff8f6169bd0cc54940977f015fab4e4b839cf7f56f0a3246862`
- **Record Count:** `20` records (`20` unique `case_id`s)
- **Split:** `10` answerable, `10` unanswerable
- **First 5 `case_id`s:** `['schedule-every-forwarding', 'schedule-job-definition', 'schedule-initializer-path', 'schedule-hashable-import', 'schedule-pending-dispatch']`
- **Usability:** Can be reused verbatim without modification.

---

## 5. Checkpoint Lifecycle Verification

Inspected `scripts/run_pilot_20.py:221-265, 663-815`:

- **Stage A (`L221-265, 663-680`):**
  - **[Verified]** When `--initial-checkpoint` is omitted and `--checkpoint-dir` does not already contain `dqn_v2_init.pt`, `_prepare_initial_checkpoint()` initializes a fresh `DQNAgent` and saves `dqn_v2_init.pt` (`checkpoint_origin="fresh_initialization"`).
  - **[Verified Risk]** If `--checkpoint-dir` already contains `dqn_v2_init.pt`, `L244` (`if not init_path.exists():`) reuses it. A fresh `--checkpoint-dir` is required to guarantee fresh weights.
- **Stage B (`L682-736, 800-818`):**
  - **[Verified]** Loads `init_ckpt_path` (`restore_rng=False`, `L698`), resets `update_count=0`, `target_sync_count=0`, `last_target_sync_update=0`, runs `DQNAgent` updates, and saves `dqn_pilot_trained.pt` after each episode with `episode`, `epsilon`, `update_count`, `target_sync_count`, `last_target_sync_update`, `target_update_interval`, `seed`, `checkpoint_origin`, and `state_schema_version`.
- **Stage C (`L738-761`):**
  - **[Verified]** Requires `trained_ckpt_path` (`dqn_pilot_trained.pt`), loads it into `RepoGuardPolicy(eval_ckpt, device="cpu")`, uses `on_step = None` (zero training updates), and evaluates all 20 cases greedily (`epsilon=0.0`, `is_greedy=True`).
- **Distinguishability:** `dqn_v2_init.pt` (`episode=0`, `checkpoint_origin="fresh_initialization"`) and `dqn_pilot_trained.pt` (`episode=1..20`, `checkpoint_origin="stage_b_from_fresh_initialization"`) have distinct filenames and metadata.

---

## 6. GPU and Qwen Lifecycle Verification

Inspected `configs/model_config.yaml`, `src/repoguard/agent/config_loader.py:135-175`, `src/repoguard/llm.py:255-350`, and `scripts/run_pilot_20.py:558-578`:

- **[Verified]** Model & Quantization: `Qwen/Qwen2.5-Coder-3B-Instruct`, `quantization_bits: 4`, `torch_dtype: float16`, `device: cuda` (`configs/model_config.yaml:1-8`).
- **[Verified]** `run_pilot_20.py` defaults to `--mock=False` (`L559`) and `--strict-gpu-nf4=True` (`L558`), passing `strict_gpu_nf4_override=True` to `build_llm_service()`.
- **[Verified]** No silent mock fallback: `build_llm_service()` (`config_loader.py:170-174`) raises `RuntimeError` if `MockLLM` is instantiated when `mock_mode=False`.
- **[Verified]** No silent FP16/CPU fallback: `LLMService` (`llm.py:289-323`) checks CUDA placement and 4-bit layers and raises `ModelInferenceError` under `strict_gpu_nf4=True`.
- **[Verified]** Single load & reuse: `build_llm_service()` is called once in `run_pilot()` (`L573`) and shared across Stage A, B, and C via `RepoGuardEnv(..., llm_service=llm)`.
- **[Verified Gap / Requires Manual Confirmation]:** `run_pilot_20.py` does **not** perform an explicit free-VRAM pre-check before `build_llm_service()` (it only logs `_collect_gpu_info()` during episodes). Free T4 VRAM (`~15 GB` total) and HuggingFace access on Colab **require manual confirmation** at runtime.

---

## 7. Artifact Isolation Verification

Proposed isolated paths for `pilot20_live_run3_reward_remediated` (not created during this audit):

- **Proposed `--run-id`:** `pilot20_live_run3_reward_remediated`
- **Proposed `--checkpoint-dir`:** `artifacts/checkpoints/pilot_20/pilot20_live_run3_reward_remediated`
  - Contains `dqn_v2_init.pt` and `dqn_pilot_trained.pt`
- **Proposed `--output-dir`:** `reports/pilot_20/pilot20_live_run3_reward_remediated`
  - Contains `traces/step_traces.jsonl`, `traces/question_traces.jsonl`, `question_results.csv`, `pilot_evaluation_summary.json`, `run_state_pilot20_live_run3_reward_remediated.json`
- **Proposed `--cache-db`:** `data/cache/operations_live_v3_reward_remediated.db` (or shared `operations_live_v2.db` if identical frozen Qwen responses are desired)
- **[Verified]** `pilot20_live_run2` is untouched (`git status --short` shows zero changes to historical artifacts/checkpoints).
- **[Verified Gap]** `run_pilot_20.py` does **not** start an MLflow run (unlike `train_agent.py`), and `pilot_evaluation_summary.json` records `git_commit` via `build_reproducibility_metadata()` (`L855-864`).

---

## 8. Effective DQN Configuration & Comparison with Previous Pilot

From `configs/rl_config.yaml:1-13` and `src/repoguard/agent/dqn.py:81-93, 146-172` (identical to `reports/pilot_20/pilot_config.yaml:38-51`):

| Hyperparameter | Effective Value | Previous Pilot (`pilot20_live_run2`) | Changed? |
|---|---|---|---|
| `state_dim` / `action_dim` | `18` / `6` | `18` / `6` | No |
| Network architecture | MLP `18 -> 128 (ReLU) -> 64 (ReLU) -> 6` | Same | No |
| Optimizer / Loss | `Adam(lr=0.0005)` / `SmoothL1Loss()` (Huber) | Same | No |
| `gamma` | `0.99` | `0.99` | No |
| `batch_size` / `replay_buffer_capacity` | `32` / `20000` | `32` / `20000` | No |
| `target_update_interval` | `100` | `100` | No |
| `epsilon_start` / `end` / `decay` | `1.0` / `0.05` / `0.995` | `1.0` / `0.05` / `0.995` | No |
| `max_steps_per_episode` | `4` | `4` | No |

**Implications of `batch_size=32` and `replay_buffer` warmup for 20 episodes:**
- Stage B runs 20 episodes (`<= 80` transitions; `pilot20_live_run2` generated `37` transitions).
- Because `DQNAgent.update()` (`dqn.py:247-248`) returns `None` while `len(replay_buffer) < 32`, the first `31` transitions perform **0** optimizer updates, leaving only `~6`–`48` updates in 20 episodes, and `target_update_interval=100` will **not** trigger any target-network sync.
- **20 episodes cannot guarantee policy convergence**; Stage C should be interpreted as a post-remediation directional/sanity check (verifying non-zero positive TD targets and non-collapsed `Q(s, ANSWER*)`), not full RL training.

---

## 9. Risks and Unresolved Issues

1. **[Verified — Operational]** Running `run_pilot_20.py` without explicit `--output-dir`, `--checkpoint-dir`, and `--run-id` flags would append to shared defaults (`reports/pilot_20`, `artifacts/checkpoints/pilot_20`).
2. **[Verified — Training Horizon]** `batch_size=32` and `target_update_interval=100` limit 20-episode Stage B learning to a handful of gradient steps with no target sync.
3. **[Verified — Tracking]** `run_pilot_20.py` does not log to MLflow (`mlflow_tracker.py` is only wired into `train_agent.py`).
4. **[Requires Manual Confirmation]** Colab T4 GPU availability, `bitsandbytes` NF4 compatibility, and HuggingFace model download/cache readiness must be confirmed on the Colab runtime before execution.

---

## 10. Commands Executed and Exact Exit Codes

1. `.\.venv\Scripts\python.exe -c "..."` (verify `data/pilot/pilot_20_questions.jsonl` count, split, IDs, SHA-256) → **Exit code `0`**
2. `Select-String -Path scripts/run_pilot_20.py ...` (check MLflow, `strict_gpu_nf4`, dir handling) → **Exit code `0`**

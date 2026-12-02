# RepoGuard — 20-Question Pilot Implementation & Readiness Report

**Date:** December 2, 2026  
**Branch:** `feat/rag-generation-evaluation` (`ff69650` + local pilot remediation changes)  
**Scope:** Offline implementation, testing, and readiness validation ONLY (live Qwen pilot, 20-episode training, and 500-question experiment NOT executed).

---

## 1. Files Modified and Created

### Modified Files
| File | Why Modification Was Necessary |
|---|---|
| `configs/model_config.yaml` | Moved decoding parameters (`max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`, `trust_remote_code`, `system_prompt`) under a canonical `generation:` section and added `strict_gpu_nf4: false`, `max_input_tokens: 2048` under `model:` so `config_loader.py` reads them instead of silently ignoring them. |
| `src/repoguard/agent/config_loader.py` | Added `validate_model_config()` to reject misplaced generation keys or unknown keys, and wired `strict_gpu_nf4` + `max_input_tokens` into `build_llm_service()`. |
| `src/repoguard/llm.py` | Added `strict_gpu_nf4` fail-fast mode (prohibiting silent CPU or FP16 fallbacks when CUDA/bitsandbytes/NF4 is unavailable), explicit `truncation=True` with `max_input_tokens`, `try/finally` CUDA OOM tensor/cache cleanup, and expanded `runtime_info()`. |
| `src/repoguard/agent/environment.py` | Eliminated double-counted `c_step` penalty on terminal steps, enforced strict `max_steps` bound by masking non-terminal actions at `current_step >= max_steps - 1`, guarded post-termination `step()` calls, and restricted `did_verify = 1.0` to `v_action.success == True`. |
| `src/repoguard/agent/dqn.py` | Added `STATE_SCHEMA_VERSION = "v2_18dim"`, `validate_checkpoint_schema()`, and `get_q_values()`, rejecting legacy checkpoints without `state_schema_version` or mismatched dimensions. |
| `src/repoguard/agent/policy.py` | Validated `STATE_SCHEMA_VERSION` in `RepoGuardPolicy._load()` and added `get_q_values()` for trace logging. |
| `src/repoguard/agent/reinforce.py` | Added `STATE_SCHEMA_VERSION` save/load consistency so `RepoGuardPolicy` and integration tests continue to validate REINFORCE checkpoints without redesigning REINFORCE. |

### Created Files
| File | Purpose |
|---|---|
| `data/pilot/pilot_20_questions.jsonl` | 20-question pilot manifest (10 answerable, 10 unanswerable/adversarial across all 11 `question_type`s and 5 repos) drawn from `phase2_benchmark_v1.jsonl` without modifying source data. |
| `scripts/run_pilot_20.py` | Dedicated pilot runner implementing Stage A (fresh v2 DQN frozen eval), Stage B (20-episode DQN training validation), and Stage C (in-sample diagnostic eval) with incremental question/step JSONL traces, atomic checkpoints, Drive mirroring, and `--resume` crash recovery. |
| `notebooks/repoguard_20_question_live_pilot.ipynb` | 33-cell Colab T4 notebook covering GPU detection, dependency checks, Drive mounting (`MyDrive/RepoGuard_Pilot_20/`), `feat/rag-generation-evaluation` checkout, `.faiss` index checks, legacy checkpoint rejection, live NF4 verification, recovery test, and Stage A/B/C execution. |
| `tests/unit/test_pilot_readiness.py` | Focused unit tests for config validation, strict GPU/NF4 guards, OOM cleanup, single step-penalty & `max_steps` enforcement, `did_verify`, legacy checkpoint rejection, manifest integrity, and controlled interruption recovery. |
| `reports/pilot_readiness_assessment.md` | Phase 0 readiness assessment. |
| `reports/pilot_implementation_plan.md` | Detailed implementation plan approved prior to edits. |
| `reports/pilot_20/pilot_config.yaml` | Exact model, generation, retrieval, RL, reward, and evaluation settings for the pilot. |

---

## 2. Offline Verification & Test Outcomes

- **Focused Pilot Readiness Tests:** `HF_HUB_OFFLINE=1 .venv\Scripts\python.exe -m pytest tests/unit/test_pilot_readiness.py -v` -> **9 passed** (0 failed).
- **Full Unit & Integration Regression Suite:** `HF_HUB_OFFLINE=1 .venv\Scripts\python.exe -m pytest tests/unit tests/integration -q` -> **Exit code 0** (1 skipped in `tests/unit/test_parser.py:269` for Windows symlink privileges; all others passed).
- **DVC Data Tests:** `HF_HUB_OFFLINE=1 .venv\Scripts\python.exe -m pytest -m dvc_data -q` -> **4 passed**.
- **Compileall:** `.venv\Scripts\python.exe -m compileall -q src scripts tests` -> **Passed (exit code 0)**.
- **Ruff (Critical & Strict on Pilot Files):**
  - `.venv\Scripts\python.exe -m ruff check --select E9,F63,F7,F82 src scripts tests` -> **All checks passed**.
  - `.venv\Scripts\python.exe -m ruff check src/repoguard/agent/config_loader.py src/repoguard/agent/environment.py src/repoguard/agent/dqn.py src/repoguard/agent/policy.py scripts/run_pilot_20.py tests/unit/test_pilot_readiness.py` -> **All checks passed**.
- **Controlled Interruption Recovery (Offline Mock):** Verified in `test_pilot_runner_traces_and_controlled_interruption_recovery` (`--interrupt-after 2` followed by `--resume` completes remaining 2 cases without rerunning the first 2, producing 4 unique `question_traces.jsonl` rows and mirrored Drive files).

---

## 3. Deviations, Known Limitations, and Untouched Artifacts

- **Stage A Initialization:** Because `artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt` is an incompatible pre-P0 legacy checkpoint (rejected by `validate_checkpoint_schema`), Stage A initializes a fresh `v2_18dim` DQN baseline (`dqn_v2_init.pt`, `checkpoint_origin="fresh_initialization"`) unless a compatible v2 checkpoint is supplied via `--initial-checkpoint`.
- **Textual `ABSTAIN`:** Prompts instruct Qwen to output `ABSTAIN` on line 1 when unsure, which `RepoGuardEnv` currently scores as a 0-claim answer. `run_pilot_20.py` logs `textual_abstain_detected` separately in `question_traces.jsonl` and `question_results.csv` without altering the 6-action space or reward formula.
- **Historical & Source Data Preserved:** `data/questions/baseline_questions.jsonl`, `data/questions/phase2_benchmark_v1.jsonl`, `data/indexes/*`, `artifacts/checkpoints/dqn/*`, `artifacts/checkpoints/reinforce/*`, `mlflow.db`, and `mlartifacts/` remain completely untouched.

---

## 4. Readiness Verdict

**Verdict: READY FOR COLAB SETUP**

- **Offline implementation verified:** Yes.
- **Offline recovery verified:** Yes (controlled interruption + `--resume` with `MockLLM`).
- **Colab notebook prepared:** Yes (`notebooks/repoguard_20_question_live_pilot.ipynb`).
- **Live Qwen NF4 execution verified:** **No** (pending Colab T4 execution).
- **Google Drive recovery verified:** **No** (pending Colab Drive mount execution).
- **Actual 20-question pilot executed:** **No** (per assignment scope).

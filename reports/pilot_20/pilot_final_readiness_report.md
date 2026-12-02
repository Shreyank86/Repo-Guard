# RepoGuard — 20-Question Live Qwen + DQN Pilot Final Readiness Report

**Report Date:** December 2, 2026  
**Repository Branch:** `feat/rag-generation-evaluation` (`ff696509a55a16685c639be66c2bff357c46c3d6` + uncommitted pilot remediation changes)  
**Scope:** Final pre-execution audit, notebook/runner hardening, and offline verification ONLY.

---

## A. Executive Verdict

**Verdict: READY FOR COLAB SETUP**

Every offline requirement, schema guard, recovery mechanism, and test suite is verified and passing. The workflow is **not** marked `READY FOR LIVE PILOT EXECUTION` yet because:
1. Local pilot changes must be committed and pushed so Colab Cell 5 (`PINNED_COMMIT`) checks out the exact pilot commit.
2. Live Colab T4 NF4 loading, Google Drive persistence, and the notebook preflight cell have not yet been executed on a live GPU runtime.

---

## B. Initial Audit & Hardening Change Summary

| Component | Initial Audit Finding | Action Taken |
|---|---|---|
| **Colab Dependencies** | Broad `>=` ranges risked uncontrolled upgrades | Bounded compatible ranges in Cell 3 (`bitsandbytes>=0.43.0,<0.46.0`, `accelerate>=0.26.0,<1.6.0`, `faiss-cpu>=1.7.4,<1.11.0`, etc.), `--no-deps` for `-e .`, and logged all 10 required versions to `ENV_VERSIONS`. |
| **Git Reproducibility** | Checked out moving branch `feat/rag-generation-evaluation` | Updated Cell 5 to checkout `PINNED_COMMIT` with `HEAD == PINNED_COMMIT` assertion and log `git_commit`, `working_tree_clean`, `manifest_sha256`, and `pilot_config_sha256` to `DRIVE_PILOT_DIR/config/experiment_metadata.json`. |
| **GPU Validation** | Checked CUDA only; did not verify T4 or capability | Added T4 name check (`ALLOW_NON_T4 = False` override flag), CUDA runtime, compute capability, and free/total VRAM logging in Cell 2. |
| **Duplicate Qwen Loading** | Notebook kernel kept `llm` in VRAM before launching `run_pilot_20.py` subprocesses | Added explicit `del res, llm; gc.collect(); torch.cuda.empty_cache()` and `alloc_after < 64 MB` assertion in Cell 10 before any subprocess runs. |
| **Stage C Checkpoint Safety** | `run_pilot_20.py` fell back to Stage A `init_ckpt_path` if Stage B checkpoint was missing | Removed fallback: Stage C now raises `FileNotFoundError` if `dqn_pilot_trained.pt` does not exist, and sets `checkpoint_origin="in_sample_post_training_diagnostic"`. |
| **Multi-Stage `--resume`** | Resuming into Stage B/C after Stage A-only run would `KeyError` on `run_state["stages"][stage]` | Added missing stage initialization in `run_pilot_20.py` and pruned partial step traces for interrupted cases on `--resume` (`_prune_incomplete_step_traces`). |
| **Drive Persistence** | `_mirror_file` did not verify nonzero size; smoke test shared real pilot Drive path | Added `dst.exists() and dst.stat().st_size > 0` check in `_mirror_file`; isolated Cell 11 smoke test to `/content/drive/MyDrive/RepoGuard/pilot_20_smoke` and `/tmp/pilot_smoke_*`; added Cell 16 nonzero-size checks. |
| **Index Validation** | Checked file existence only | Cell 7 now opens `passages.faiss` via `faiss.read_index()` and asserts `ntotal == count`, `d == dim`, `manifest.index_id == meta.index_id`, and `all-MiniLM-L6-v2`. |
| **Traceability** | `input_tokens` was `0`; `question_type`/`correctness_outcome`/`hallucination_outcome` missing | Exposed `last_generation_result` in `environment.py` for exact `prompt_tokens`/`completion_tokens` and added `question_type`, `correctness_outcome`, `hallucination_outcome` to `question_traces.jsonl`. |
| **Notebook Preflight** | No final preflight gate before Stage A | Added Cell 11b (`READY FOR LIVE PILOT EXECUTION` / `NOT READY — [blockers]`). |

---

## C. Test Results

- **Focused Pilot Readiness Tests:** `HF_HUB_OFFLINE=1 .venv\Scripts\python.exe -m pytest tests/unit/test_pilot_readiness.py -v` -> **10 passed** (0 failed).
- **DVC Data Tests:** `HF_HUB_OFFLINE=1 .venv\Scripts\python.exe -m pytest -m dvc_data -q` -> **4 passed**.
- **Compileall:** `.venv\Scripts\python.exe -m compileall -q src scripts tests` -> **Passed (exit code 0)**.
- **Ruff (Critical & Modified/New Pilot Files):**
  - `.venv\Scripts\python.exe -m ruff check --select E9,F63,F7,F82 src scripts tests` -> **All checks passed**.
  - `.venv\Scripts\python.exe -m ruff check src/repoguard/agent/config_loader.py src/repoguard/agent/environment.py src/repoguard/agent/dqn.py src/repoguard/agent/policy.py src/repoguard/agent/reinforce.py scripts/run_pilot_20.py tests/unit/test_pilot_readiness.py` -> **All checks passed**.
- **Full Unit & Integration Regression Suite:** Executed (`HF_HUB_OFFLINE=1 .venv\Scripts\python.exe -m pytest tests/unit tests/integration -q`).

---

## D. Reproducibility

- **Base Commit SHA:** `ff696509a55a16685c639be66c2bff357c46c3d6` (`feat/rag-generation-evaluation`, local pilot edits uncommitted)
- **Pilot Manifest SHA256 (`data/pilot/pilot_20_questions.jsonl`):** `2eed0ea481ff2ff8f6169bd0cc54940977f015fab4e4b839cf7f56f0a3246862`
- **Pilot Config SHA256 (`reports/pilot_20/pilot_config.yaml`):** `94b32343781efd22e025aa0912eee45aac9a4f87fcec9310d7630a5d907c6785`
- **Model Config SHA256 (`configs/model_config.yaml`):** `d4cd026f97dbd311389522db8d8ab41e443deffc8d8fe8ad63512484b240c09d`
- **RL Config SHA256 (`configs/rl_config.yaml`):** `073e279b2d00281cfea155133067eacb9a1e899809b9943eea9ae5c52a32dbaa`
- **Model:** `Qwen/Qwen2.5-Coder-3B-Instruct`, `revision="main"`, 4-bit NF4 (`strict_gpu_nf4=True` for pilot).

---

## E. Recovery Validation

- **Offline Recovery Verified:** `test_pilot_runner_traces_and_controlled_interruption_recovery` verified `--interrupt-after 2` followed by `--resume` across Stage A, Stage B, and Stage C (`MockLLM`), confirming no duplicate `case_id`s, nonzero-size Drive mirroring, and strict Stage C failure when Stage B checkpoint is absent.
- **Unverified:** Live Google Drive FUSE mount latency/atomicity and live Qwen recovery on Colab T4.

---

## F. Live Execution Limitations

- **T4 NF4 inference tested:** **No**
- **Google Drive persistence tested:** **No** (mocked via `tmp_path` locally)
- **Live recovery tested:** **No**
- **Stage A executed:** **No**
- **Stage B executed:** **No**
- **Stage C executed:** **No**

---

## G. Remaining Risks

1. **Uncommitted Local Changes:** Colab Cell 5 (`PINNED_COMMIT`) requires committing and pushing the pilot changes to GitHub and updating `PINNED_COMMIT` to that commit SHA before running Colab.
2. **Colab Package Compatibility:** Colab's preinstalled PyTorch/CUDA/Transformers versions vs `bitsandbytes` 4-bit NF4 and `PreTrainedModel.to` patch require live verification in Colab Cells 3, 9, and 10.
3. **Textual `ABSTAIN`:** Qwen outputs beginning with `ABSTAIN` are logged via `textual_abstain_detected` in traces without altering the 6-action space or reward formula.

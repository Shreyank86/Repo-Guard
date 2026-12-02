# RepoGuard — Colab Pilot Run 3 Notebook Audit & Corrections Report

**Audit Date:** December 2, 2026  
**Experiment ID:** `pilot20_live_run3_reward_remediated`  
**Scope:** Notebook-only audit and targeted hardening (`notebooks/repoguard_20_question_live_pilot.ipynb`). No live pilot, DQN training, or Qwen inference executed; no RL/eval/retrieval source code modified.

---

## A. Files Changed

| File | Purpose |
|---|---|
| `notebooks/repoguard_20_question_live_pilot.ipynb` | Hardened cache isolation, stale artifact protection, manifest SHA-256 enforcement (LF-normalized), 12-key Phase 3C reward validation, Phase 4A trace/outcome alignment preflight, per-repo Drive index/repo restoration, strict `pip check` conflict validation, and Stage B 20-episode documentation. |
| `reports/pilot_20/pilot_run3_notebook_audit.md` | This audit and validation report. |

---

## B. Git Commit Verification

- **Requested Pinned SHA:** `f6d629aeeb513e93dbed709e0dc9f65e9333ae08` (`f6d629a Complete RepoGuard reward and evaluation remediation`)
- **Verified SHA:** `f6d629aeeb513e93dbed709e0dc9f65e9333ae08` (preserved unchanged).
- **Phase 3C Present:** **Yes** — `src/repoguard/agent/environment.py` implements all 9 `SemanticOutcome` values (`CORRECT_ANSWER`, `PARTIALLY_SUPPORTED_ANSWER`, `UNSUPPORTED_ANSWER`, `REFUTED_ANSWER`, `INCONCLUSIVE_VERIFICATION`, `EXPLICIT_LLM_ABSTAIN`, `CLAIM_EXTRACTION_FAILURE`, `MALFORMED_GENERATION`, `CONTROLLER_ABSTAIN`); `configs/rl_config.yaml` defines all 12 reward keys (`r_correct`, `r_partial_scale`, `r_unsupported_scale`, `r_unsupported_lambda_cap`, `r_refuted_scale`, `r_abstain`, `r_abstain_answerable`, `r_extraction_failure`, `r_malformed`, `c_token`, `token_budget_ref`, `c_step`).
- **Phase 4A Present:** **Yes** — `src/repoguard/agent/action_executor.py` implements `GenerationOutcome` (`EXPLICIT_LLM_ABSTAIN`, `SUBSTANTIVE_ANSWER`, `EMPTY_OR_MALFORMED`) and `classify_generation_outcome()`; `scripts/run_pilot_20.py` records `final_action`, `generation_outcome`, `semantic_outcome`, `abstained`, `controller_abstained`, `llm_abstained`, `hallucination_outcome`, and `correctness_outcome`.
- **Note on Subsequent Commits (`f6d629a..HEAD`):** `edf9284` only added `tests/unit/test_evaluation_alignment.py` CI `sys.path` fix, DVC metadata (`9358b97`), and notebook edits; `f6d629a` contains the full Phase 3C + Phase 4A implementation.

---

## C. Corrections Made

1. **Cache Isolation (Cell 2):** Updated `CACHE_DB` from `data/cache/operations_live_v3_reward_remediated.db` to `data/cache/pilot20_live_run3_reward_remediated.db` (shared across Stages A, B, and C; isolated from historical caches and `/tmp/` smoke test).
2. **Stale Artifact Protection (Cell 18):** Replaced single-file `dqn_pilot_trained.pt` check with a full scan of `OUTPUT_DIR`, `CHECKPOINT_DIR`, and `CACHE_DB`; fails fast listing any pre-existing files without deleting them.
3. **Manifest Integrity (Cell 14 & Cell 24):**
   - **Finding:** `f6d629a:data/pilot/pilot_20_questions.jsonl` has LF line endings (`13,928` bytes, SHA-256 `80f9fb8bf8929d133777880feb9537101fa5527ebc14a8ae17bfc9f93e6279e2`), whereas Windows CRLF checkout (`13,948` bytes) gives `2eed0ea481ff2ff8f6169bd0cc54940977f015fab4e4b839cf7f56f0a3246862` for the exact same 20 lines.
   - **Fix:** Cell 14 now enforces `MANIFEST_LF_SHA256 == "80f9fb8bf8929d133777880feb9537101fa5527ebc14a8ae17bfc9f93e6279e2"` (platform-independent across Windows and Colab Linux) and validates `expected_facts` types; Cell 24 records both `manifest_sha256` and `manifest_lf_sha256`.
4. **Reward Validation (Cell 14):** Expanded preflight assertions to verify all 12 Phase 3C reward/cost keys exist in both `rl_config.yaml` and `build_env_kwargs()`.
5. **Phase 4A Validation (Cell 14 & Cell 34):** Added preflight assertions for `SemanticOutcome.EXPLICIT_LLM_ABSTAIN`, `classify_generation_outcome`, and all 7 Phase 4A fields in `scripts/run_pilot_20.py`; Cell 34 now asserts all 8 Phase 4A columns in `question_results.csv`.
6. **DVC / Index Restoration (Cell 16):** Updated restoration to check per-repository completeness (`indexes` and `repos`) so an existing but incomplete local directory still restores missing files from `/content/drive/MyDrive/RepoGuard/data/`.
7. **Dependency Validation (Cell 8):** Replaced `!pip check || true` with explicit `pip check` output and assertion on critical packages (`torch`, `transformers`, `accelerate`, `bitsandbytes`, `faiss`, `sentence-transformers`, `pydantic`, `pyyaml`, `numpy`, `repoguard`).
8. **Stage B Episode Count (Cell 29):** Verified `scripts/run_pilot_20.py` has no `--episodes` flag and runs 1 episode per manifest case (`20` episodes); documented this in Cell 29 markdown.
9. **Result Export & Drive Persistence (Cells 34 & 36):** Verified `run_pilot_20.py` Stage A/B/C flags, Drive mirroring, distinct checkpoint SHA-256 verification, and `dqn_v2_init.pt` Drive copy.

---

## D. Validation Performed

| Check | Result | Notes |
|---|---|---|
| Git SHA & Phase 3C/4A source inspection (`f6d629a`) | **Passed** | All Phase 3C & 4A symbols verified in `environment.py`, `action_executor.py`, `rl_config.yaml`, `run_pilot_20.py`. |
| Manifest LF vs CRLF byte verification | **Passed** | Confirmed `80f9fb8bf...` (LF) and `2eed0ea48...` (CRLF) represent identical 20-case content. |
| Notebook JSON & Python `ast.parse` across all 37 cells | **Passed** | `AST_PARSE_OK: all 37 cells valid`. |
| `git status -s` & `git diff --check` | **Passed** | Only `notebooks/repoguard_20_question_live_pilot.ipynb` (plus pre-existing `mlflow.db`) modified; 0 whitespace errors. |
| Live Colab T4 GPU, `pip check` on Colab, Qwen NF4 load, Drive mount, Stages A/B/C | **Requires manual Colab execution** | Not executed per task scope. |

---

## E. Remaining Blockers

1. Commit and push `notebooks/repoguard_20_question_live_pilot.ipynb` (keeping `mlflow.db` excluded) if you want the updated notebook pulled from GitHub, or upload/open the updated `.ipynb` directly in Google Colab (Cell 12 checks out `f6d629aeeb513e93dbed709e0dc9f65e9333ae08` cleanly regardless).
2. Ensure `/content/drive/MyDrive/RepoGuard/data/indexes` and `repos` are populated on Google Drive before running Cell 16.

---

## F. Final Recommendation

**READY FOR MANUAL PREFLIGHT**

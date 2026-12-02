# RepoGuard — Phase 3D: Final Validation Audit (READ-ONLY)

**Date:** December 2, 2026  
**Scope:** Read-only validation of Phase 1 (claim extractor), Phase 2 (`GenerationOutcome`), and Phase 3C (reward remediation) prior to launching the next controlled pilot.  
**Status:** Audit complete. Zero source, test, config, prompt, dataset, checkpoint, or trace files were modified.

---

## 1. Executive Summary

- **RL Environment & Reward Contract (`RepoGuardEnv`):** **Verified sound.** All nine `SemanticOutcome` categories are implemented in [`environment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L109-L644), `configs/rl_config.yaml` is fully wired through [`config_loader.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/config_loader.py#L28-L265) to all four RL scripts, policy inputs are strictly isolated from ground-truth metadata, and historical artifacts are untouched.
- **Blocking Issue for Pilot Execution (Critical Evaluation Misalignment):** Offline evaluation in [`scripts/run_pilot_20.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_pilot_20.py#L444-L458) (`L444-L458`, `L830`) and [`scripts/evaluate_rl.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/evaluate_rl.py#L235-L270) (`L235-L270`) still assumes **only** `RLAction.ABSTAIN` represents abstention (`abstained=(final_action == RLAction.ABSTAIN.value)`). Consequently, `GenerationOutcome.EXPLICIT_LLM_ABSTAIN` during `ANSWER` / `ANSWER_WITH_EVIDENCE` is still counted as `abstained=False` and logged as a **hallucination** on unanswerable questions.
- **Recommendation:** **NOT READY** for the next controlled pilot (`run_pilot_20.py`) until `run_pilot_20.py` and `evaluate_rl.py` are aligned with `GenerationOutcome` (Phase 4 / evaluation alignment). The RL environment itself (`RepoGuardEnv`) **is** ready for reward-correct training.

---

## 2. Reward Branch Validation

Inspected [`environment.py:415-479`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L415-L479) (`_compute_answer_outcome`), [`environment.py:481-671`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L481-L671) (`step`), [`config_loader.py:28-265`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/config_loader.py#L28-L265), [`configs/rl_config.yaml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/configs/rl_config.yaml), and [`tests/unit/test_reward_remediation.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_reward_remediation.py).

| Check | Status | Source Evidence |
|---|---|---|
| All 9 `SemanticOutcome` values defined & reachable | **Pass** | `environment.py:109-120, 428, 436, 457, 460, 463, 466, 469, 474, 570, 633` |
| `EXPLICIT_LLM_ABSTAIN` & `EMPTY_OR_MALFORMED` checked before `extract_claims()` | **Pass** | `environment.py:424-437` |
| `CLAIM_EXTRACTION_FAILURE` (`not v_res.claims`) checked before `REFUTED` / `UNSUPPORTED` | **Pass** | `environment.py:456-458` (`-0.1`) |
| `has_refuted` overrides matched expected facts | **Pass** | `environment.py:459-461` (`-r_refuted_scale * lambda`) |
| Zero `expected_facts` on `answerable=True` never gets `+1.0` | **Pass** | `environment.py:462-464` (`0.0`, `INCONCLUSIVE_VERIFICATION`, `zero_expected_facts=True` at `L598-622`) |
| `CORRECT_ANSWER` requires `required_facts > 0` (`matched_facts == required_facts and all_verified`) | **Pass** | `environment.py:465-467` (`+1.0`; `required_facts == 0` intercepted at `L462`) |
| `PARTIALLY_SUPPORTED_ANSWER` capped at `<= 0.5` | **Pass** | `environment.py:468-472` (`round(0.5 * min(1.0, matched_facts / max(1, required_facts)), 4)`) |
| `UNSUPPORTED_ANSWER` uses `-0.2 * min(lambda, 2.5)` regardless of `answerable` | **Pass** | `environment.py:473-477` |
| `CONTROLLER_ABSTAIN` (`RLAction.ABSTAIN`) gives `0.0` (`unans`) / `-0.25` (`ans`) | **Pass** | `environment.py:633-636` |
| Token cost `T = c_token * min(1.0, tokens_spent / token_budget_ref)` applied once at terminal step | **Pass** | `environment.py:280-285, 646-656` |
| Non-terminal step cost `-c_step = -0.01` applied once per non-terminal step; `step_penalty = 0.0` on terminal step | **Pass** | `environment.py:489, 649-656` |

---

## 3. Inconclusive Verification Audit

Inspected [`verifier.py:64-240`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/verification/verifier.py#L64-L240), [`environment.py:456-477`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L456-L477), and [`environment.py:564-582`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L564-L582):

1. **On `VERIFY` (`step()`, `L564-582`):** If `not v_action.success`, `not v_res.claims`, or any claim has `VerdictStatus.UNVERIFIABLE`, `semantic_outcome` is set to `SemanticOutcome.INCONCLUSIVE_VERIFICATION` and `reward = -c_step = -0.01`. `did_verify` semantics remain unchanged.
2. **Substantive answer with 0 extracted claims vs. inconclusive verification:** Distinct on `ANSWER*` — `claims == []` maps to `CLAIM_EXTRACTION_FAILURE` (`-0.1`, `L456-458`), whereas `answerable=True` with `required_facts == 0` maps to `INCONCLUSIVE_VERIFICATION` (`0.0`, `L462-464`).
3. **Mixed `VERIFIED` + `UNVERIFIABLE` claims on `ANSWER*`:**
   - If the verified claim matches an expected fact (`matched_facts > 0`) and no claim is `REFUTED`, `L468-472` awards `PARTIALLY_SUPPORTED_ANSWER` (`+0.5 * k / n`), even though `all_verified` is `False`.
   - If `matched_facts == 0`, it falls into `else:` (`L473-477`, `UNSUPPORTED_ANSWER`, `-0.2 * min(lambda, 2.5)`).
4. **All-`UNVERIFIABLE` claims on `ANSWER*` (e.g., `AMBIGUOUS_SYMBOL`, `SEMANTIC_CLAIM`, `UNRESOLVED_CALL`, `FILE_UNINDEXED`):**
   - Because `_compute_answer_outcome()` has no `all_unverifiable` (or `has_unverifiable and matched_facts == 0`) branch, all-`UNVERIFIABLE` claims on `ANSWER*` fall into `else:` (`L473-477`) and are classified as `SemanticOutcome.UNSUPPORTED_ANSWER` (`-0.2 * min(lambda, 2.5)`) rather than `INCONCLUSIVE_VERIFICATION` (`0.0`).

---

## 4. Evaluation Alignment Audit

Inspected [`scripts/run_pilot_20.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_pilot_20.py), [`scripts/evaluate_rl.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/evaluate_rl.py), [`scripts/run_phase2_baselines.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_phase2_baselines.py), and [`src/repoguard/evaluation/generation_metrics.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/evaluation/generation_metrics.py):

| Evaluation Requirement | Status | Observed Code Evidence |
|---|---|---|
| `EXPLICIT_LLM_ABSTAIN` counted as abstention | **FAIL** | `run_pilot_20.py:830` sets `abstained=(r["final_action"] == RLAction.ABSTAIN.value)`. `run_pilot_20.py:444-458` marks `ANSWER*` on `not case.answerable` as `hallucination_outcome = True` and `correctness_outcome = "unanswerable_answered"`. `evaluate_rl.py:235-255` similarly hardcodes `abstained=False` for `ANSWER*` and counts `not case.answerable` as `hallucinations += 1`. |
| `RLAction.ABSTAIN` distinguishable from textual LLM abstention | **Partial** | `final_action` is recorded, but `GenerationCaseInput.abstained` in `run_pilot_20.py:830` and `evaluate_rl.py:248,265` collapses textual abstention into non-abstained answers rather than tracking both `controller_abstained` and `llm_abstained`. |
| Empty/malformed generations counted separately | **Partial** | `generation_metrics.py:322-329` (`evaluate_case_faithfulness`) flags `status="empty_answer"`, but `run_pilot_20.py` does not record `generation_outcome` or `semantic_outcome` in `question_traces.jsonl` / `step_traces.jsonl`. |
| Claim extraction failures not counted as hallucinations | **Pass (in `generation_metrics.py`) / Partial (in `run_pilot_20.py`)** | `generation_metrics.py:332-339` sets `status="zero_extracted_claims"`, and `evaluate_case_correctness` (`L469-475`) classifies it as `unverifiable` (`reason="zero_extracted_claims"`). However, `run_pilot_20.py:448` marks `not case.answerable` with 0 claims as `hallucination_outcome = True`. |
| Unsupported vs. refuted distinguishable | **Pass** | `generation_metrics.py:353-366` and `454-479` separate `all_refuted` / `contradictory_or_refuted_claim` from `unverifiable`. |
| Consistent abstention definitions across scripts | **FAIL** | `run_phase2_baselines.py:119` checks `abstained = first_line == "abstain"`, whereas `run_pilot_20.py:830` and `evaluate_rl.py:248` check only `RLAction.ABSTAIN`. |

---

## 5. Policy-Input Isolation Audit

Traced the complete training and evaluation call paths:
- **`RepoGuardEnv.reset()` / `step()` (`environment.py:413, 667`):** Returns `np.array(self.state.to_tensor(), dtype=np.float32)` (18 dimensions from `StateVector.to_tensor()`, `schemas.py:467-490`). `info["answerable"]` is returned in `reset()` `info` (`L409`) for logging only.
- **DQN & REINFORCE Training (`scripts/train_agent.py:378-406`):**
  - `obs, info = env.reset(...)` (`L378`)
  - `action = agent.select_action(obs, ...)` (`L388, L390`) — receives **only** `obs` and `valid_mask`.
  - `next_obs, reward, done, _, step_info = env.step(action)` (`L392`)
  - DQN pushes `(obs, action, reward, next_obs, done, next_mask)` to `agent.replay_buffer` (`L398`); REINFORCE calls `agent.store_reward(reward)` (`L404`).
- **Pilot Loop (`scripts/run_pilot_20.py:296-309`):** `select_fn(obs, mask)` and `on_step_fn(obs, action_idx, reward, next_obs, done, next_mask)` receive only `obs`, `mask`, `reward`, `done`, and `next_mask`.
- **Policy Networks (`dqn.py:78-93, 191-235`; `reinforce.py:72-90`):** Forward passes consume only the 18-dimensional state tensor. Ground-truth `answerable` and `expected_facts` never enter `StateVector`, `valid_action_mask()`, retrieval, or prompts.

---

## 6. Configuration Consistency Audit

Checked all RL environment entry points across `scripts/`:

| Entry Point | Loads `configs/rl_config.yaml`? | Uses `build_env_kwargs()`? | Source Lines |
|---|---|---|---|
| `scripts/train_agent.py` | Yes (`load_runtime_configs(ROOT / "configs")`) | Yes (`**build_env_kwargs(rl_cfg, model_cfg)`) | `L59`, `L215-221` |
| `scripts/run_pilot_20.py` | Yes (`load_runtime_configs(ROOT / "configs")`) | Yes (`**build_env_kwargs(rl_cfg, model_cfg)`) | `L510`, `L553-560` |
| `scripts/run_episodes.py` | Yes (`load_runtime_configs(ROOT / "configs")`) | Yes (`**build_env_kwargs(rl_cfg, model_cfg)`) | `L40`, `L109-115` |
| `scripts/evaluate_rl.py` | Yes (`load_runtime_configs(ROOT / "configs")`) | Yes (`**build_env_kwargs(rl_cfg, model_cfg)`) | `L60`, `L157-163` |

- `DEFAULT_RL_CONFIG["rewards"]` in `config_loader.py:28-44` matches `configs/rl_config.yaml:15-31` identically.
- `validate_rl_config()` (`config_loader.py:74-122`) rejects unknown keys and out-of-bounds reward/cost values (`ValueError`), verified by `test_yaml_reward_config_wiring_and_validation`.

---

## 7. Historical Experiment Integrity

- `git status --short` confirms **zero** modifications to any checkpoint, pilot trace, dataset, prompt, or historical report.
- `reports/pilot_20/pilot_config.yaml`, `pilot_implementation_report.md`, and `pilot_final_readiness_report.md` preserve their original timestamps (`2026-12-02 18:39:33`).
- `scripts/run_pilot_20.py:563` assigns a distinct `pilot_run_id` (`--run-id` or `pilot20_%Y%m%d_%H%M%S`), isolating new runs from `pilot20_live_run2`.

---

## 8. Findings Ranked by Severity

### Critical
1. **Evaluation Scripts Misclassify `EXPLICIT_LLM_ABSTAIN` as Non-Abstained / Hallucination**
   - **Locations:** [`scripts/run_pilot_20.py:444-458, 830`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_pilot_20.py#L444-L458), [`scripts/evaluate_rl.py:235-270`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/evaluate_rl.py#L235-L270).
   - **Observed Behaviour:** `abstained` is set solely from `final_action == RLAction.ABSTAIN`. When Qwen outputs `"ABSTAIN ..."` under `ANSWER` / `ANSWER_WITH_EVIDENCE` on an unanswerable question, `run_pilot_20.py:448` sets `hallucination_outcome = True` and `correctness_outcome = "unanswerable_answered"`, and `evaluate_generation()` receives `abstained=False`.
   - **Expected Behaviour:** `EXPLICIT_LLM_ABSTAIN` should be recognized via `GenerationOutcome` / `info["generation_outcome"]`, counted in abstention metrics (while keeping `RLAction.ABSTAIN` vs. `EXPLICIT_LLM_ABSTAIN` distinguishable), and never counted as a hallucination.
   - **Consequence:** Launching a controlled pilot before fixing this will distort pilot abstention rates, hallucination rates, and `pilot_evaluation_summary.json`.

### Medium
2. **`UNVERIFIABLE` Claims on `ANSWER*` Map to `UNSUPPORTED_ANSWER` Instead of `INCONCLUSIVE_VERIFICATION`**
   - **Location:** [`src/repoguard/agent/environment.py:456-477`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L456-L477).
   - **Observed Behaviour:** When `verify()` returns all `VerdictStatus.UNVERIFIABLE` claims (e.g., `AMBIGUOUS_SYMBOL`, `SEMANTIC_CLAIM`, `UNRESOLVED_CALL`, `FILE_UNINDEXED`) and `matched_facts == 0`, `_compute_answer_outcome()` routes to `else:` (`SemanticOutcome.UNSUPPORTED_ANSWER`, `-0.2 * min(lambda, 2.5)`), whereas `VERIFY` routes `UNVERIFIABLE` claims to `INCONCLUSIVE_VERIFICATION` (`L564-570`).
   - **Expected Behaviour (Design Question):** Decide whether all-`UNVERIFIABLE` claims on `ANSWER*` should remain penalized as `UNSUPPORTED_ANSWER` (`-0.2 * min(lambda, 2.5)`) to discourage ungrounded claims, or receive `INCONCLUSIVE_VERIFICATION` (`0.0`).
3. **`run_pilot_20.py` Traces Do Not Yet Log `generation_outcome` or `semantic_outcome`**
   - **Location:** [`scripts/run_pilot_20.py:336-490`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_pilot_20.py#L336-L490).
   - **Observed Behaviour:** `step_info` now emits `generation_outcome`, `semantic_outcome`, `zero_expected_facts`, and `insufficient_annotation`, but `run_pilot_20.py` does not yet persist them into `step_traces.jsonl` / `question_traces.jsonl`.
   - **Expected Behaviour:** Persist these fields so post-pilot audits can directly inspect Phase 2/3 outcomes without re-running classification.

### Low
4. **Inconsistent Abstention Definition Across Baseline vs. RL Evaluation Scripts**
   - **Locations:** [`scripts/run_phase2_baselines.py:119`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_phase2_baselines.py#L119) vs. [`scripts/run_pilot_20.py:830`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_pilot_20.py#L830) and [`scripts/evaluate_rl.py:248`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/evaluate_rl.py#L248).
   - **Observed Behaviour:** Baseline runner detects first-line `"abstain"`, while RL runners check only `RLAction.ABSTAIN`.

---

## 9. Recommendation

**NOT READY** for the next controlled pilot (`scripts/run_pilot_20.py`).

- **Why:** While `RepoGuardEnv` reward semantics, configuration wiring, policy-input isolation, and unit/CI tests (`310 passed, 1 skipped`) are validated and ready for training, **Critical Finding #1** (`run_pilot_20.py` and `evaluate_rl.py` still treating `EXPLICIT_LLM_ABSTAIN` as `abstained=False` and `hallucination_outcome=True`) will corrupt pilot evaluation metrics if run as-is.
- **Next Step (upon approval):** Proceed to evaluation alignment in `scripts/run_pilot_20.py` and `scripts/evaluate_rl.py` before launching the next pilot.

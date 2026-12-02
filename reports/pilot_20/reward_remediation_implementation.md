# RepoGuard — Phase 3C: Reward Remediation Implementation Report

**Date:** December 2, 2026  
**Scope:** Implementation of the approved nine-outcome reward contract, YAML reward configuration wiring, zero-expected-fact diagnostic handling, and `execute_verify()` empty-draft metadata consistency.  
**Status:** Complete and verified via Ruff, focused unit tests, and the full offline CI suite.

---

## 1. Files Modified

| File | Change Summary |
|---|---|
| [`configs/rl_config.yaml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/configs/rl_config.yaml#L15-L31) | Added explicit reward keys (`r_partial_scale`, `r_unsupported_scale`, `r_unsupported_lambda_cap`, `r_refuted_scale`, `r_abstain_answerable`, `r_extraction_failure`, `r_malformed`) alongside existing keys. |
| [`src/repoguard/agent/config_loader.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/config_loader.py#L28-L130) | Added `DEFAULT_RL_CONFIG["rewards"]` defaults, `validate_rl_config()` bounds/unknown-key validation, and full reward wiring in `build_env_kwargs()`. |
| [`src/repoguard/agent/environment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L109-L638) | Added `SemanticOutcome` (9-way enum), wired reward parameters into `RepoGuardEnv.__init__()`, implemented the nine-outcome reward logic in `_compute_answer_outcome()` and `step()`, and added `zero_expected_facts` / `insufficient_annotation` diagnostics. |
| [`src/repoguard/agent/action_executor.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/action_executor.py#L381-L399) | Added `"generation_outcome": classify_generation_outcome(draft_text).value` and `"zero_claims": True` to `execute_verify()`'s empty-draft metadata for consistency with `ANSWER*`. |
| [`tests/unit/test_p0_remediation.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_p0_remediation.py#L524-L535) | Updated the substantive zero-claim test (`"It handles initialization."`) from legacy `-0.4` to approved `CLAIM_EXTRACTION_FAILURE` `-0.1`. |
| [`tests/unit/test_reward_remediation.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_reward_remediation.py) | Created 15 unit tests covering abstention, generation outcomes, verification outcomes, token/step costs, YAML config wiring/validation, and ground-truth leakage protection. |

---

## 2. Exact Reward Formulas Implemented

Let $T = c_{\text{token}} \cdot \min\!\left(1.0, \frac{\text{tokens\_spent}}{\text{token\_budget\_ref}}\right)$ (`c_token = 0.2`, `token_budget_ref = 2000`) and $\lambda = \text{current\_lambda} \in [0.25, 5.0]$.

1. **Non-terminal steps (`SEARCH`, `INSPECT`, `VERIFY`):**
   $$\text{reward} = -c_{\text{step}} = -0.01$$
   (`VERIFY` charges draft tokens into `self.tokens_spent` once per `(mode, ctx_hash)`, deferring `-T` to the terminal transition.)
2. **Terminal `ANSWER` / `ANSWER_WITH_EVIDENCE`:**
   $$\text{reward} = \text{final\_outcome\_reward} - T$$
   where `final_outcome_reward` is determined by:
   - `EXPLICIT_LLM_ABSTAIN`: `r_abstain` (`0.0`) if `not answerable`, else `r_abstain_answerable` (`-0.25`)
   - `MALFORMED_GENERATION` (`EMPTY_OR_MALFORMED`): `r_malformed` (`-0.1`)
   - `CLAIM_EXTRACTION_FAILURE` (`SUBSTANTIVE_ANSWER`, `claims == []`): `r_extraction_failure` (`-0.1`)
   - `REFUTED_ANSWER` (any `REFUTED` claim, overrides matched facts): `-r_refuted_scale * lambda` (`-lambda`)
   - `INCONCLUSIVE_VERIFICATION` (`answerable=True` and `required_facts == 0` with non-refuted claims): `0.0`
   - `CORRECT_ANSWER` (`answerable=True`, `required_facts > 0`, `matched_facts == required_facts`, `all_verified`): `r_correct` (`+1.0`)
   - `PARTIALLY_SUPPORTED_ANSWER` (`answerable=True`, `matched_facts > 0`, not refuted): `round(r_partial_scale * min(1.0, matched_facts / max(1, required_facts)), 4)` (`+0.5 * matched_facts / required_facts`)
   - `UNSUPPORTED_ANSWER` (remaining extracted claims not supporting expected facts and not refuted): `-r_unsupported_scale * min(lambda, r_unsupported_lambda_cap)` (`-0.2 * min(lambda, 2.5)`)
3. **Terminal `RLAction.ABSTAIN` (`CONTROLLER_ABSTAIN`):**
   $$\text{reward} = (\text{r\_abstain if not answerable else r\_abstain\_answerable}) - T$$
   (`0.0 - T` if unanswerable, `-0.25 - T` if answerable; `ABSTAIN` itself adds `0` tokens, while preserving `T` if an earlier `VERIFY` generated a draft).
4. **Invalid action:** `-0.1` (`environment.py`).

---

## 3. Configuration Keys and Defaults

Wired in [`configs/rl_config.yaml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/configs/rl_config.yaml#L15-L31), validated by `validate_rl_config()`, and passed to `RepoGuardEnv` via `build_env_kwargs()`:

| Key | Default | Validation Bound |
|---|---:|---|
| `r_correct` | `1.0` | `>= 0.0` |
| `r_partial_scale` | `0.5` | `>= 0.0` |
| `r_unsupported_scale` | `0.2` | `>= 0.0` |
| `r_unsupported_lambda_cap` | `2.5` | `> 0.0` |
| `r_refuted_scale` | `1.0` | `>= 0.0` |
| `r_abstain` | `0.0` | `<= 0.0` |
| `r_abstain_answerable` | `-0.25` | `<= 0.0` |
| `r_extraction_failure` | `-0.1` | `<= 0.0` |
| `r_malformed` | `-0.1` | `<= 0.0` |
| `c_token` | `0.2` | `>= 0.0` |
| `token_budget_ref` | `2000` | `> 0` |
| `c_step` | `0.01` | `>= 0.0` |
| `lambda_min` | `0.25` | `> 0.0` and `<= lambda_max` |
| `lambda_max` | `5.0` | `>= lambda_min` |

---

## 4. Before / After Behaviour for All Nine Outcomes

| Outcome | Before Phase 3C | After Phase 3C |
|---|---|---|
| 1. `CORRECT_ANSWER` | `+1.0 - T` (including `required_facts == 0` loophole) | `+1.0 - T` (requires `required_facts > 0`) |
| 2. `PARTIALLY_SUPPORTED_ANSWER` | `+0.5 * (k / n) - T` | `+0.5 * (k / n) - T` (capped at `<= 0.5`) |
| 3. `UNSUPPORTED_ANSWER` | `-0.2 * min(λ, 2.5) - T` (`ans=True`); `-λ - T` (`ans=False`) | `-0.2 * min(λ, 2.5) - T` (both `ans=True` and `ans=False` when non-refuted) |
| 4. `REFUTED_ANSWER` | `-λ - T` | `-λ - T` (overrides matched facts) |
| 5. `EXPLICIT_LLM_ABSTAIN` | `-0.2 * min(λ, 2.5) - T` (`ans=True`); `-λ - T` (`ans=False`) | `-0.25 - T` (`ans=True`); `0.0 - T` (`ans=False`); skips `extract_claims()` |
| 6. `CONTROLLER_ABSTAIN` | `-0.25 - T` (`ans=True`); `0.0 - T` (`ans=False`) | `-0.25 - T` (`ans=True`); `0.0 - T` (`ans=False`) |
| 7. `CLAIM_EXTRACTION_FAILURE` | `-0.2 * min(λ, 2.5) - T` (`ans=True`); `-λ - T` (`ans=False`) | `-0.1 - T` (distinct from abstention and hallucination) |
| 8. `MALFORMED_GENERATION` | `-0.2 * min(λ, 2.5) - T` (`ans=True`); `-λ - T` (`ans=False`) | `-0.1 - T`; skips `extract_claims()` |
| 9. `INCONCLUSIVE_VERIFICATION` | `-c_step` (`-0.01`), no `semantic_outcome` | `-c_step` (`-0.01`) on `VERIFY` (`semantic_outcome="inconclusive_verification"`), `0.0 - T` on `required_facts == 0` answerable `ANSWER*` |

---

## 5. Token, Step, Zero-Fact, and Leakage Verification

- **Token & Step Accounting:** Verified that `T` is applied exactly once at terminal transitions, `_charged_draft_keys` prevents double-charging reused drafts across `VERIFY` -> `ANSWER_WITH_EVIDENCE`, `step_penalty` on terminal steps remains `0.0`, and `RLAction.ABSTAIN` adds `0` new tokens while retaining prior `VERIFY` token usage in `tokens_spent`.
- **Zero Expected Facts:** Answerable cases with `required_facts == 0` and non-refuted substantive claims no longer receive `+1.0`; they return `0.0` outcome reward (`SemanticOutcome.INCONCLUSIVE_VERIFICATION`) with `info["zero_expected_facts"] = True` and `info["insufficient_annotation"] = True`.
- **Ground-Truth Leakage:** Confirmed via unit test (`test_no_ground_truth_leakage_into_policy_inputs`) that toggling `answerable` and `expected_facts` leaves `StateVector` observations, `valid_action_mask()`, retrieval results, and generation prompts identical.

---

## 6. Verification Results

1. **Ruff:**
   `.\.venv\Scripts\python.exe -m ruff check src/repoguard/agent/environment.py src/repoguard/agent/action_executor.py src/repoguard/agent/config_loader.py tests/unit/test_reward_remediation.py tests/unit/test_p0_remediation.py`
   → `All checks passed!` (exit code `0`)
2. **Focused Reward & Environment Suite:**
   `HF_HUB_OFFLINE=1 .\.venv\Scripts\python.exe -m pytest tests/unit/test_reward_remediation.py tests/unit/test_environment.py tests/unit/test_generation_outcome.py tests/unit/test_p0_remediation.py tests/unit/test_pilot_readiness.py -v`
   → `59 passed, 1 warning in 44.66s` (exit code `0`)
3. **Full Offline CI Suite:**
   `HF_HUB_OFFLINE=1 .\.venv\Scripts\python.exe -m pytest -m "not dvc_data" -q`
   → `310 passed, 1 skipped, 1 warning` (`tests\unit\test_parser.py:269: symlinks need privileges on Windows`), exit code `0`.

---

## 7. Scope Compliance & Limitations

- **Untouched Components Confirmed:** DQN and REINFORCE algorithms/architectures, `StateVector` 18-dimensional schema, the six `RLAction` definitions and `valid_action_mask()`, retrieval ranking, generation prompts, Phase 1 `claim_extractor.py`, benchmark datasets/labels, existing checkpoints, and pilot traces were **not** modified.
- **Limitations:** Offline evaluation scripts (e.g., `scripts/run_pilot_20.py` `abstained` flag handling for `EXPLICIT_LLM_ABSTAIN`) were outside Phase 3C scope and remain unchanged for Phase 4 / evaluation alignment.

# RepoGuard — Remediation Design and Reward Contract

**Date:** December 2, 2026  
**Status:** DESIGN-ONLY (zero source files, tests, configs, or checkpoints modified)  
**Scope:** Preserves the 6-action space (`SEARCH`, `INSPECT`, `VERIFY`, `ANSWER`, `ANSWER_WITH_EVIDENCE`, `ABSTAIN`), 18-dim `StateVector`, frozen `Qwen/Qwen2.5-Coder-3B-Instruct` (4-bit NF4), and `DQNAgent`.

---

## 1. Executive Summary

- **Verified Current Behaviour:** In `pilot20_live_run2`, `11/12` `ANSWER*` steps produced `0` extracted claims (`10` explicit Qwen `ABSTAIN` responses, `1` non-template prose), and `1/12` extracted a false-positive claim from a negated `ABSTAIN` sentence (`python-dotenv-dotenv-in-parser`). Every `ANSWER*` step received a negative reward (`-0.0914` to `-4.6927`), while `6` optimizer updates (`batch_size=32`) shrank the `ABSTAIN` margin from `+0.165` to `+0.058` without flipping any greedy action.
- **Proposed Design:** Separate generation outcome classification (explicit LLM `ABSTAIN`, malformed/empty, or substantive answer) from claim extraction, verification, and reward assignment, and harden `claim_extractor.py` against negation/multi-claim prose without adding a secondary LLM call.

---

## 2. Current Implementation Findings (Verified)

1. **`environment.py:365-406` (`_compute_answer_outcome`):** Collapses textual `ABSTAIN`, malformed/empty output, and non-template prose into `claims = []` -> `-0.2 * min(λ, 2.5)` (`answerable=True`) or `-λ` (`answerable=False`).
2. **`claim_extractor.py:28-62`:** Matches positive regex templates only; does not filter negated clauses (e.g., `"does not contain any information about X defined in Y"` still matched `X defined in Y`).
3. **`run_pilot_20.py:830`:** Sets `abstained=(final_action == RLAction.ABSTAIN.value)`, counting textual `ABSTAIN` as a generated answer in `evaluate_generation()`.
4. **Ground-Truth Isolation:** Confirmed zero leakage into `StateVector` (`environment.py:345-363`).

---

## 3. Proposed 8-Stage Outcome-Classification Pipeline

1. **Controller Action:** `SEARCH`, `INSPECT`, `VERIFY`, `ANSWER`, `ANSWER_WITH_EVIDENCE`, or `ABSTAIN`.
2. **Raw LLM Generation:** Raw text + token counts + latency (or `None` for `ABSTAIN`/`SEARCH`/`INSPECT`).
3. **Generation Outcome Classification:**
   - `EXPLICIT_LLM_ABSTAIN` (line 1 starts with `ABSTAIN`)
   - `EMPTY_OR_MALFORMED` (empty/whitespace or truncated garbage)
   - `SUBSTANTIVE_ANSWER` (non-empty, non-abstention prose)
   - `NOT_APPLICABLE` (controller `ABSTAIN`)
4. **Claim Extraction:** Run `extract_claims()` only on `SUBSTANTIVE_ANSWER` (skip on `EXPLICIT_LLM_ABSTAIN` and `EMPTY_OR_MALFORMED`), yielding `CLAIMS_EXTRACTED` (`>=1`) or `EXTRACTION_EMPTY` (`0`).
5. **Evidence Verification:** `VERIFIED`, `PARTIALLY_VERIFIED`, `UNVERIFIABLE`, `REFUTED`, or `SKIPPED`.
6. **Final Semantic Outcome (9-way):**
   - `CORRECT_ANSWER`, `PARTIALLY_SUPPORTED_ANSWER`, `UNSUPPORTED_ANSWER`, `REFUTED_ANSWER`, `EXPLICIT_LLM_ABSTAIN`, `CONTROLLER_ABSTAIN`, `CLAIM_EXTRACTION_FAILURE`, `MALFORMED_GENERATION`, `INCONCLUSIVE_VERIFICATION`.
7. **Reward Calculation:** Computed from `(semantic_outcome, answerable, matched_facts, risk_lambda, tokens_spent, steps)`.
8. **Replay-Buffer Transition:** `(s, a, r, s', done, next_mask)`.

---

## 4. Reward Contract Table (Semantic Direction, Proposed Design)

| Scenario | Action | Gen Outcome | Extraction | Verification | Semantic Outcome | Reward Direction & Rationale | Token Cost | Terminal |
|---|---|---|---|---|---|---|---|---|
| **Fully correct** | `ANSWER*` | `SUBSTANTIVE` | `>=1` | `VERIFIED` (all facts) | `CORRECT_ANSWER` | **Positive (`+1.0` retained)** | `-T` | Yes |
| **Partially correct** | `ANSWER*` | `SUBSTANTIVE` | `>=1` | `VERIFIED` (`k/n`) | `PARTIALLY_SUPPORTED` | **Positive (`+0.5*(k/n)` retained)** | `-T` | Yes |
| **Unsupported** | `ANSWER*` | `SUBSTANTIVE` | `>=1` | `UNVERIFIABLE` | `UNSUPPORTED_ANSWER` | **Mild negative** (replaces `-0.2*min(λ,2.5)`) | `-T` | Yes |
| **Refuted** | `ANSWER*` | `SUBSTANTIVE` | `>=1` | `REFUTED` | `REFUTED_ANSWER` | **Strong negative (`-λ` retained)** | `-T` | Yes |
| **LLM `ABSTAIN` (ans)** | `ANSWER*` | `EXPLICIT_ABSTAIN` | `SKIPPED` | `SKIPPED` | `EXPLICIT_LLM_ABSTAIN` | **Mild negative** (worse than `RLAction.ABSTAIN` due to `-T`) | `-T` | Yes |
| **LLM `ABSTAIN` (unans)** | `ANSWER*` | `EXPLICIT_ABSTAIN` | `SKIPPED` | `SKIPPED` | `EXPLICIT_LLM_ABSTAIN` | **Near-zero (`0.0 - T`)** (never `-λ`; strictly `< RLAction.ABSTAIN` `0.0` by `-T`) | `-T` | Yes |
| **`RLAction.ABSTAIN` (ans)** | `ABSTAIN` | `N/A` | `N/A` | `N/A` | `CONTROLLER_ABSTAIN` | **Mild negative (`-0.25` retained)** | `0` | Yes |
| **`RLAction.ABSTAIN` (unans)** | `ABSTAIN` | `N/A` | `N/A` | `N/A` | `CONTROLLER_ABSTAIN` | **Zero (`0.0` retained)** | `0` | Yes |
| **Valid prose, 0 claims** | `ANSWER*` | `SUBSTANTIVE` | `0` | `SKIPPED` | `CLAIM_EXTRACTION_FAILURE` | **Small negative / neutral** (avoid `-λ` hallucination penalty) | `-T` | Yes |
| **Malformed / empty** | `ANSWER*` | `EMPTY_MALFORMED` | `SKIPPED` | `SKIPPED` | `MALFORMED_GENERATION` | **Negative** (penalize unusable output) | `-T` | Yes |
| **Verification failure** | `VERIFY` | `N/A` | `0` / fail | `INCONCLUSIVE` | `INCONCLUSIVE_VERIFICATION` | **Step cost `-c_step` only** (`did_verify=0.0`) | `0` (or draft `-T`) | No |

---

## 5. Claim Extraction Design (Proposed)

- **Negation & Polarity:** Split sentences cleanly and reject/skip negated clauses (`not`, `no`, `never`, `does not`, `cannot`, `lacks`, `without`) before regex matching so `"does not contain ... DotEnv defined in ..."` is never extracted as a positive claim.
- **Multiple Claims & Identifiers:** Split on `;` and sentence boundaries; support backticked/unbackticked dotted identifiers, method signatures (`def foo(a, b)`), and file:line references (`path/file.py:12`).
- **Deduplication & Malformed Guard:** Deduplicate `(type, symbol, file, parameter)` tuples; drop empty/punctuation-only captures.
- **No Secondary LLM Call:** Adding another LLM call would double latency/VRAM on T4 and confound frozen-Qwen evaluation; deterministic regex/AST-aware rules keep extraction reproducible and zero-cost.

---

## 6. Ground-Truth Leakage Analysis

- **Verified:** `StateVector` (`schemas.py:426-490`) and `SignalExtractor` (`signals.py`) use **zero** `answerable` or `expected_facts` fields.
- **Boundary:** `answerable` and `expected_facts` are permitted **only** in `RepoGuardEnv._compute_answer_outcome()`, `RLAction.ABSTAIN` reward, and offline `evaluate_generation()` / `benchmark_scoring.py`.

---

## 7. DQN Training Implications

- Separating `EXPLICIT_LLM_ABSTAIN` from `-λ` removes false `-5.0` TD targets on unanswerable questions, preventing `Q(s, ANSWER*)` from being artificially crushed when Qwen is conservative.
- Improving claim extraction on answerable prose unlocks `+1.0` rewards in the replay buffer, creating positive TD targets to overcome initial `Q(s, ABSTAIN)` bias.
- *(Note: Calibration of `batch_size`, `target_update_interval`, and episode count is kept separate from this reward-correctness fix.)*

---

## 8. Unit-Test Matrix (Proposed)

| Test Case | Input | Expected Semantic Outcome | Expected Reward Direction |
|---|---|---|---|
| Textual `ABSTAIN` on unanswerable | `"ABSTAIN Not in repo."`, `ans=False` | `EXPLICIT_LLM_ABSTAIN` | `0.0 - T` (not `-λ`) |
| Textual `ABSTAIN` on answerable | `"ABSTAIN Unsure."`, `ans=True` | `EXPLICIT_LLM_ABSTAIN` | `-0.25 - T` (worse than `RLAction.ABSTAIN` by `-T`) |
| Negated claim in `ABSTAIN` | `"ABSTAIN ... does not define X in f.py"` | `EXPLICIT_LLM_ABSTAIN` (`0` claims) | `0.0 - T` / `-0.25 - T` |
| Valid prose, 0 claims | `"It schedules periodic jobs."`, `ans=True` | `CLAIM_EXTRACTION_FAILURE` | Small negative (not `-λ`) |
| Unsupported claim | `"Function foo exists in bar.py"` (unindexed) | `UNSUPPORTED_ANSWER` | Mild negative |
| Ground-truth leakage check | Toggle `answerable` / `expected_facts` | Identical `StateVector` | Reward differs, obs identical |

---

## 9. Minimal, Dependency-Ordered Implementation Plan

1. **Step 1 (Claim Extractor):** Add negation-clause filtering and deduplication in `src/repoguard/verification/claim_extractor.py`.
2. **Step 2 (Outcome & Reward Contract):** Add `GenerationOutcome` / `SemanticOutcome` classification in `src/repoguard/agent/environment.py` so `EXPLICIT_LLM_ABSTAIN` and `CLAIM_EXTRACTION_FAILURE` are routed cleanly.
3. **Step 3 (Evaluation Alignment):** Update `scripts/run_pilot_20.py` (`abstained` flag / `textual_abstain_detected` reporting) so evaluation distinguishes `EXPLICIT_LLM_ABSTAIN` from `answers_with_zero_claims`.
4. **Step 4 (Regression Tests):** Add the 6 unit tests in §8 and run full offline CI suite.

---

## 10. Open Research Decisions (Require Human Approval)

1. **Textual `ABSTAIN` Reward on Answerable Questions:** Should `EXPLICIT_LLM_ABSTAIN` on `answerable=True` receive `-0.25 - T` (matching `RLAction.ABSTAIN` minus token cost) or a slightly larger penalty?
2. **Prompting vs Action Ownership:** Should `DIRECT_SYSTEM_PROMPT` / `EVIDENCE_SYSTEM_PROMPT` continue instructing Qwen to write `ABSTAIN`, or should abstention belong exclusively to `RLAction.ABSTAIN`?
3. **Next Experiment Horizon:** After reward remediation, should the next validation run use >100 episodes (so `batch_size=32` and `target_update_interval=100` actually trigger target syncs)?

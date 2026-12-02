# RepoGuard — Phase 2: Generation Outcome Classification Report

**Date:** December 2, 2026  
**Scope:** Explicit generation outcome classification in `action_executor.py` and `environment.py` (no reward-coefficient, DQN, state, action, prompt, or dataset changes).

---

## 1. Classification Logic

Implemented `GenerationOutcome` (`str, Enum`) and `classify_generation_outcome(text: str | None) -> GenerationOutcome` in `src/repoguard/agent/action_executor.py`:

- **`EMPTY_OR_MALFORMED`:** `text` is not a `str` or `text.strip()` is empty.
- **`EXPLICIT_LLM_ABSTAIN`:** First non-empty line matches `^(?:\*{1,2}|`)?ABSTAIN(?:\*{1,2}|`)?(?:[:\s\-–—.!]|$)` (case-insensitive). Ordinary prose containing `"abstain"` mid-sentence (e.g., `"I must abstain from guessing."`) is **not** classified as `EXPLICIT_LLM_ABSTAIN`.
- **`SUBSTANTIVE_ANSWER`:** All other non-empty text.

Controller-selected `RLAction.ABSTAIN` remains a separate controller outcome and does not invoke `classify_generation_outcome()`.

---

## 2. Files Modified / Created

- **Modified:** `src/repoguard/agent/action_executor.py` — Added `GenerationOutcome`, `classify_generation_outcome()`, and `generation_outcome` metadata in `execute_verify()` (skipping `extract_claims()` on `EXPLICIT_LLM_ABSTAIN`).
- **Modified:** `src/repoguard/agent/environment.py` — Wired `classify_generation_outcome()` into `_compute_answer_outcome()`, skipping `extract_claims()` on `EXPLICIT_LLM_ABSTAIN` and `EMPTY_OR_MALFORMED`, preserving `last_draft_text` and `last_generation_outcome`, and emitting `generation_outcome` in `step()` `info`.
- **Created:** `tests/unit/test_generation_outcome.py` — 12 focused unit tests.

---

## 3. Compatibility & Limitations

- **Backward Compatibility:** Reward formulas and coefficients are unchanged; `VerificationResult(verdict="unsupported", claims=[])` is still returned for non-substantive generations.
- **Remaining Limitation:** Phase 2 intentionally stops before changing reward coefficients; `EXPLICIT_LLM_ABSTAIN` still receives the existing 0-claim reward until Phase 3 (Reward Remediation) is approved.

---

## 4. Test Results

- **Ruff:** `.\.venv\Scripts\python.exe -m ruff check src/repoguard/agent/action_executor.py src/repoguard/agent/environment.py tests/unit/test_generation_outcome.py` → **All checks passed**.
- **Focused Tests:** `test_generation_outcome.py` + `test_environment.py` + `test_p0_remediation.py` → **29 passed**.
- **Full Offline CI Suite:** `HF_HUB_OFFLINE=1 .\.venv\Scripts\python.exe -m pytest -m "not dvc_data" -q` (executed).

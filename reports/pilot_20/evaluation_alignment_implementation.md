# RepoGuard — Phase 4A: Evaluation and Trace Remediation Report

**Date:** December 2, 2026  
**Scope:** Aligning evaluation scripts (`run_pilot_20.py`, `evaluate_rl.py`, `run_phase2_baselines.py`) and pilot trace schemas with Phase 2 `GenerationOutcome` and Phase 3C `SemanticOutcome` classifications.  
**Status:** Complete and verified via Ruff, focused unit tests, and the full offline CI suite.

---

## 1. Files Modified

| File | Change Summary |
|---|---|
| [`src/repoguard/evaluation/outcome_alignment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/evaluation/outcome_alignment.py) | Created shared `EvaluationOutcomeSummary`, `classify_evaluation_outcome()`, and `normalize_historical_question_record()` helpers reusing `classify_generation_outcome()` and `SemanticOutcome`. |
| [`scripts/run_pilot_20.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_pilot_20.py#L32-L885) | Replaced duplicate `_detect_textual_abstain` logic with `classify_generation_outcome()`, persisted outcome metadata into `step_traces.jsonl`, `question_traces.jsonl`, `question_results.csv`, and `pilot_evaluation_summary.json`, and added historical record normalization when reading existing traces. |
| [`scripts/evaluate_rl.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/evaluate_rl.py#L45-L345) | Replaced `abstained=False` assumption on `ANSWER*` with `classify_evaluation_outcome()`, separated `controller_abstained` vs. `llm_abstained` vs. overall `abstained`, and stopped counting `EXPLICIT_LLM_ABSTAIN` as an answered hallucination. |
| [`scripts/run_phase2_baselines.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_phase2_baselines.py#L11-L125) | Replaced custom `first_line == "abstain"` string check with `classify_generation_outcome(text) == GenerationOutcome.EXPLICIT_LLM_ABSTAIN`. |
| [`tests/unit/test_evaluation_alignment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_evaluation_alignment.py) | Added 10 focused unit tests covering all 13 required evaluation alignment, trace persistence, and historical compatibility scenarios. |

---

## 2. Before / After Abstention Behaviour

| Aspect | Before Phase 4A | After Phase 4A |
|---|---|---|
| **RL `ANSWER*` with `"ABSTAIN ..."`** | `run_pilot_20.py:830` & `evaluate_rl.py:248` set `abstained=False`, marking unanswerable cases as `hallucination_outcome=True` / `unanswerable_answered`. | Classified as `llm_abstained=True`, `abstained=True`, `hallucination_outcome=False`, `correctness_outcome="llm_abstained_unanswerable"` (or `"llm_abstained_answerable"`). |
| **Controller `RLAction.ABSTAIN`** | Marked `abstained=True` (`correctness_outcome="abstained"`). | Marked `controller_abstained=True`, `llm_abstained=False`, `abstained=True`, `generation_outcome=None`, `correctness_outcome="controller_abstained_answerable"` / `"controller_abstained_unanswerable"`. |
| **Overall abstention counting** | Only `RLAction.ABSTAIN` counted in RL; baselines used a separate `first_line == "abstain"` check. | Unified via `classify_generation_outcome()` and `abstained = bool(controller_abstained or llm_abstained)` (counted at most once per episode). |

---

## 3. Correctness and Hallucination Metric Definitions

Implemented in [`outcome_alignment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/evaluation/outcome_alignment.py):

- **Controller Abstention (`RLAction.ABSTAIN`):** `controller_abstained_answerable` / `controller_abstained_unanswerable`; `hallucination_outcome = False`.
- **Explicit LLM Abstention (`EXPLICIT_LLM_ABSTAIN`):** `llm_abstained_answerable` / `llm_abstained_unanswerable`; `hallucination_outcome = False`; excluded from answered attempts and `evaluate_generation()` faithfulness/correctness denominators (`abstained=True`).
- **Empty / Malformed (`EMPTY_OR_MALFORMED`):** `malformed_generation`; `hallucination_outcome = False`; distinct from abstention and refuted/unsupported claims.
- **Substantive Prose, 0 Claims (`CLAIM_EXTRACTION_FAILURE`):** `claim_extraction_failure`; `hallucination_outcome = False` (never auto-labelled hallucination).
- **Refuted (`REFUTED` claim):** `refuted`; `hallucination_outcome = True`.
- **Unanswerable Answered (substantive, non-abstaining, non-refuted):** `unanswerable_answered`; `hallucination_outcome = True`; `semantic_outcome` preserved separately from `refuted_answer`.
- **Correct / Partial / Unsupported / Inconclusive (`answerable=True`):** `full`, `partial`, `unsupported` (`hallucination_outcome = False`), or `inconclusive_verification` (`required_facts == 0` or all-`UNVERIFIABLE` claims).

---

## 4. Trace Schema Changes & Historical Compatibility

- **`step_traces.jsonl`, `question_traces.jsonl`, `question_results.csv`:** Now persist `generation_outcome`, `semantic_outcome`, `controller_abstained`, `llm_abstained`, `abstained`, `correctness_outcome`, `hallucination_outcome`, `zero_expected_facts`, and `insufficient_annotation` (alongside `final_action`).
- **`pilot_evaluation_summary.json`:** Each stage now includes `outcome_breakdown` summarizing `controller_abstained`, `llm_abstained`, `abstained`, `hallucinations`, `zero_expected_facts`, `insufficient_annotation`, and counts by `generation_outcomes`, `semantic_outcomes`, and `correctness_outcomes`.
- **Historical Compatibility:** `normalize_historical_question_record()` lazily backfills missing fields in memory when reading older traces without modifying any historical files on disk. When historical records lack claim-level verdicts and have `verdict="unsupported"` without explicit `ABSTAIN` text, `semantic_outcome` and `correctness_outcome` are recorded as `"unknown"` rather than fabricated.

---

## 5. Inconclusive Verification Handling

- Phase 3C reward calculation in `environment.py` was **not** modified.
- Evaluation (`classify_evaluation_outcome()`) identifies `inconclusive_verification` when `required_facts == 0` (insufficiently annotated answerable case) or when all extracted claims have `VerdictStatus.UNVERIFIABLE`.
- **Documented Discrepancy:** On `ANSWER*` with all-`UNVERIFIABLE` claims and `matched_facts == 0`, Phase 3C `environment.py` assigns `SemanticOutcome.UNSUPPORTED_ANSWER` (`-0.2 * min(lambda, 2.5)`), which `classify_evaluation_outcome()` preserves in `semantic_outcome` when `step_info` provides it, while reporting `correctness_outcome = "inconclusive_verification"` and `hallucination_outcome = False` for evaluation clarity.

---

## 6. Verification Results

1. **Ruff:**
   `.\.venv\Scripts\python.exe -m ruff check src/repoguard/evaluation/outcome_alignment.py scripts/run_pilot_20.py scripts/evaluate_rl.py scripts/run_phase2_baselines.py tests/unit/test_evaluation_alignment.py`
   → `All checks passed!` (exit code `0`)
2. **Focused Evaluation & Trace Suite:**
   `HF_HUB_OFFLINE=1 .\.venv\Scripts\python.exe -m pytest tests/unit/test_evaluation_alignment.py tests/unit/test_pilot_readiness.py tests/unit/test_generation_metrics.py tests/unit/test_generation_outcome.py -v`
   → `44 passed, 1 warning in 24.73s` (exit code `0`)
3. **Full Offline CI Suite:**
   `HF_HUB_OFFLINE=1 .\.venv\Scripts\python.exe -m pytest -m "not dvc_data" -q`
   → `320 passed, 1 skipped, 1 warning` (`tests\unit\test_parser.py:269: symlinks need privileges on Windows`), exit code `0`.

---

## 7. Scope Compliance & Remaining Limitations

- **Untouched Components Confirmed:** `src/repoguard/agent/environment.py`, `src/repoguard/agent/action_executor.py`, reward formulas/coefficients, DQN/REINFORCE algorithms, `StateVector`, 6 actions/masks, retrieval ranking, generation prompts, benchmark datasets/labels, existing checkpoints, and historical pilot traces were **not** modified.
- **Limitations:** Downstream plotting scripts consuming `evaluate_rl.py` CSV/JSON outputs were not modified; new columns (`Controller Abstained`, `LLM Abstained`) are additive and preserve all existing column names.

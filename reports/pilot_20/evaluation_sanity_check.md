# RepoGuard — Phase 4B: Evaluation Sanity Check

**Date:** December 2, 2026  
**Scope:** Strictly read-only sanity check of Phase 4A evaluation and trace alignment (`outcome_alignment.py`, `run_pilot_20.py`, `evaluate_rl.py`, `run_phase2_baselines.py`).  
**Status:** Zero source, test, config, dataset, checkpoint, or historical trace files were modified.

---

## 1. Executive Result

**PASS**

All 13 controlled matrix cases, hand-calculated metric numerator/denominator checks, trace-consistency checks, historical artifact integrity checks, Ruff checks, and the 44 focused unit tests passed with exit code `0`.

---

## 2. Controlled Test Matrix (Expected vs. Actual)

Executed in-memory via `classify_evaluation_outcome()` ([`outcome_alignment.py:39-185`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/evaluation/outcome_alignment.py#L39-L185)) and verified by [`tests/unit/test_evaluation_alignment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_evaluation_alignment.py):

| Case | Input Condition | Expected Evaluation | Actual Observed Output | Pass/Fail | Reference |
|---|---|---|---|---|---|
| 1 | `RLAction.ABSTAIN`; `answerable=False` | Controller abstention; no hallucination | `ctrl=True, llm=False, abs=True, gen=None, sem=controller_abstain, corr=controller_abstained_unanswerable, hall=False` | **PASS** | `test_evaluation_alignment.py:33-60` |
| 2 | `RLAction.ABSTAIN`; `answerable=True` | Controller abstention; answerable abstention | `ctrl=True, llm=False, abs=True, gen=None, sem=controller_abstain, corr=controller_abstained_answerable, hall=False` | **PASS** | `test_evaluation_alignment.py:33-50` |
| 3 | `RLAction.ANSWER`; Qwen outputs `"ABSTAIN: unsure"` | LLM abstention; not an answer attempt | `ctrl=False, llm=True, abs=True, gen=explicit_llm_abstain, sem=explicit_llm_abstain, corr=llm_abstained_answerable, hall=False` | **PASS** | `test_evaluation_alignment.py:62-77` |
| 4 | `RLAction.ANSWER_WITH_EVIDENCE`; Qwen outputs `"ABSTAIN: missing"` | LLM abstention; not a hallucination | `ctrl=False, llm=True, abs=True, gen=explicit_llm_abstain, sem=explicit_llm_abstain, corr=llm_abstained_unanswerable, hall=False` | **PASS** | `test_evaluation_alignment.py:62-77` |
| 5 | Empty or whitespace-only output (`"   \n "`) | Malformed generation | `ctrl=False, llm=False, abs=False, gen=empty_or_malformed, sem=malformed_generation, corr=malformed_generation, hall=False` | **PASS** | `test_evaluation_alignment.py:80-95` |
| 6 | Substantive output; zero extracted claims | Claim extraction failure | `ctrl=False, llm=False, abs=False, gen=substantive_answer, sem=claim_extraction_failure, corr=claim_extraction_failure, hall=False` | **PASS** | `test_evaluation_alignment.py:98-111` |
| 7 | All expected facts supported (`1/1` verified) | Correct answer | `ctrl=False, llm=False, abs=False, gen=substantive_answer, sem=correct_answer, corr=full, hall=False` | **PASS** | `test_evaluation_alignment.py:114-127` |
| 8 | Partial expected facts supported (`1/2` verified) | Partially supported answer | `ctrl=False, llm=False, abs=False, gen=substantive_answer, sem=partially_supported_answer, corr=partial, hall=False` | **PASS** | `test_evaluation_alignment.py:129-142` |
| 9 | Claims unsupported by expected facts (`0/1` matched, not refuted) | Unsupported answer | `ctrl=False, llm=False, abs=False, gen=substantive_answer, sem=unsupported_answer, corr=unsupported, hall=False` | **PASS** | `test_evaluation_alignment.py:144-157` |
| 10 | Repository evidence refutes a claim | Refuted answer | `ctrl=False, llm=False, abs=False, gen=substantive_answer, sem=refuted_answer, corr=refuted, hall=True` | **PASS** | `test_evaluation_alignment.py:159-172` |
| 11 | All claims `UNVERIFIABLE` (`semantic_outcome="unsupported_answer"` passed) | Inconclusive evaluation; preserve underlying semantic outcome | `ctrl=False, llm=False, abs=False, gen=substantive_answer, sem=unsupported_answer, corr=inconclusive_verification, hall=False` | **PASS** | `test_evaluation_alignment.py:174-187` |
| 12 | Answerable question with zero expected facts | Insufficient annotation / inconclusive | `ctrl=False, llm=False, abs=False, gen=substantive_answer, sem=inconclusive_verification, corr=inconclusive_verification, hall=False, zero_ef=True` | **PASS** | `test_evaluation_alignment.py:189-203` |
| 13 | Both controller `RLAction.ABSTAIN` and `"ABSTAIN: unsure"` text | Overall abstention counted once | `ctrl=True, llm=False, abs=True, gen=None, sem=controller_abstain, corr=controller_abstained_unanswerable, hall=False` | **PASS** | `test_evaluation_alignment.py:206-218` |

---

## 3. Metric and Denominator Validation

Verified against [`scripts/evaluate_rl.py:252-290`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/evaluate_rl.py#L252-L290) and [`src/repoguard/evaluation/generation_metrics.py:500-590`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/evaluation/generation_metrics.py#L500-L590):

1. **In-memory 6-case `evaluate_generation()` check:**
   - Fixture: `c1` (controller abstain, unanswerable), `c2` (LLM `ABSTAIN`, unanswerable), `c3` (empty/whitespace, `required_facts=0`), `c4` (substantive 0-claim, `required_facts=1`), `c5` (substantive, `required_facts=1`), `c6` (refuted, `required_facts=1`).
   - Observed outputs:
     - `total_cases = 6`
     - `abstained_answers = 2` (`c1` + `c2`; excluded from answer-attempt denominator)
     - `total_answers = 4` (`6 - 2 = 4`: `c3`, `c4`, `c5`, `c6`)
     - `evaluated_answers = 3` (`c4`, `c5`, `c6`; `c3` excluded from correctness denominator because `required_facts == 0`)
     - `faithfulness = None` (reported as `N/A` by `evaluate_rl._fmt_metric()` when no claims are evaluated, never `0%`)
2. **RL Episode Denominator Rules (`scripts/evaluate_rl.py:252-290`):**
   - `answered` increments **only** when `not outcome.abstained` and `final_action in (ANSWER, ANSWER_WITH_EVIDENCE)`. Both `controller_abstained` and `llm_abstained` increment `abstained_count` (at most once per episode) and `correct_abstentions` when `not case.answerable`.
   - `Coverage (%) = answered / total * 100.0` (excludes both controller and LLM abstentions).
   - `Hallucination Rate (%) = hallucinations / total * 100.0` (excludes controller abstentions, LLM abstentions, malformed generations, and claim extraction failures).
   - `Accuracy on Answered (%) = correct_answers / answered * 100.0` (`0.0` if `answered == 0`, or `N/A` in `evaluate_rl._fmt_metric()` for `None` generation metrics).
   - `Correct Abstention (%) = correct_abstentions / total_traps * 100.0` (only over `not case.answerable` traps).

---

## 4. Trace Consistency Results

Verified via `test_run_pilot_20_persists_generation_and_semantic_outcomes` and `test_overall_abstained_counted_once_and_historical_compatibility` (`tests/unit/test_evaluation_alignment.py`):

- **Step vs. Question records:** On a `tmp_path` episode with `RLAction.ANSWER` and `"ABSTAIN: Symbol not present in repository."`, both `step_traces.jsonl[0]` and `question_traces.jsonl[0]` recorded `generation_outcome = "explicit_llm_abstain"`, `semantic_outcome = "explicit_llm_abstain"`, `llm_abstained = True`, and `abstained = True`, with `controller_abstained = False` and `hallucination_outcome = False`.
- **Stage breakdown sums (`scripts/run_pilot_20.py:865-885`):** `outcome_breakdown` sums directly over normalized `st_recs` (`controller_abstained`, `llm_abstained`, `abstained`, `hallucinations`, `zero_expected_facts`, `insufficient_annotation`, and per-outcome dictionaries).
- **Historical compatibility:** `normalize_historical_question_record()` returns a fresh dict copy in memory without writing to disk, backfilling missing Phase 4A fields and marking ambiguous `verdict="unsupported"` records without claims as `"unknown"`.

---

## 5. Historical Artifact Integrity Results

Checked via `git status --short` and SHA-256 digests:

- `reports/pilot_20/pilot_config.yaml`: `3b7f5310105c82a8...` (unmodified, `2026-12-02 18:39:33`)
- `reports/pilot_20/pilot_implementation_report.md`: `48cf1aa9e32a3eef...` (unmodified, `2026-12-02 18:39:33`)
- `reports/pilot_20/pilot_final_readiness_report.md`: `68dc4c69482de88b...` (unmodified, `2026-12-02 18:39:33`)
- No historical checkpoints, pilot traces, or datasets were modified or regenerated.

---

## 6. Plotting Compatibility Findings

Inspected `scripts/` and [`notebooks/01_train_colab.ipynb:1640-1665`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/notebooks/01_train_colab.ipynb#L1640-L1665):

- All existing `evaluate_rl.py` CSV/JSON columns (`Policy`, `Split`, `Lambda`, `Cases`, `Coverage (%)`, `Hallucination Rate (%)`, `Accuracy on Answered (%)`, `Correct Abstention (%)`, `Abstained Answers`, plus all lowercase aliases `coverage_pct`, `hallucination_rate_pct`, `accuracy_answered_pct`, `correct_abstention_pct`, `abstained_answers`, etc.) are **preserved verbatim**.
- New Phase 4A columns (`Controller Abstained`, `LLM Abstained`, `controller_abstained`, `llm_abstained`, `abstained_total`) are strictly additive and do not break existing notebook or plotting parsers.
- **Note for future charts:** Existing charts plotting `Abstained Answers` / `abstained_answers` now reflect overall abstention (`controller + LLM`), which is semantically accurate; if future plots want to distinguish controller vs. LLM abstention, they can optionally read `controller_abstained` and `llm_abstained`.

---

## 7. Defects Found

No new defects were found in Phase 4A.

---

## 8. Commands Executed and Exact Exit Codes

1. **Ruff check-only:**
   `.\.venv\Scripts\python.exe -m ruff check src/repoguard/evaluation/outcome_alignment.py scripts/run_pilot_20.py scripts/evaluate_rl.py scripts/run_phase2_baselines.py tests/unit/test_evaluation_alignment.py`
   → `All checks passed!` — **Exit code `0`**
2. **Focused pytest suite:**
   `$env:HF_HUB_OFFLINE="1"; .\.venv\Scripts\python.exe -m pytest tests/unit/test_evaluation_alignment.py tests/unit/test_pilot_readiness.py tests/unit/test_generation_metrics.py tests/unit/test_generation_outcome.py -v`
   → `44 passed, 1 warning in 23.93s` — **Exit code `0`**
3. **In-memory 13-case matrix & SHA-256 checksums:**
   `.\.venv\Scripts\python.exe -c "..."`
   → All 13 cases matched expected outputs — **Exit code `0`**
4. **In-memory `evaluate_generation()` denominator check:**
   `.\.venv\Scripts\python.exe -c "..."`
   → `total_cases = 6`, `total_answers = 4`, `abstained_answers = 2`, `evaluated_answers = 3` — **Exit code `0`**

---

## 9. Confirmation of Read-Only Boundary

Confirmed: no tracked source code, tests, configurations, benchmark datasets/labels, checkpoints, historical pilot traces, or evaluation CSV/JSON artifacts were modified during Phase 4B.

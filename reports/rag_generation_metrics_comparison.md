# RepoGuard — RAG Generation Metrics Before/After Comparison Report

**Date:** December 2, 2026  
**Branch:** `feat/rag-generation-evaluation` (branched from `main` @ `164262f`)  
**Scope:** Evaluation measurement capability comparison — evaluating whether adding **Faithfulness**, **Answer Relevance**, and **Answer Correctness** exposes quality/grounding gaps hidden by prior evaluation metrics.  
**Note:** This report measures *evaluation framework capability* over preserved historical artifacts and controlled mock replays. It does **not** alter Qwen weights or claim improved live RL accuracy.

---

## 1. Summary Comparison Table (Phase 1 Real Qwen Baseline Replay: `dbader/schedule`, `n=100`)

Replaying preserved real `Qwen/Qwen2.5-Coder-3B-Instruct` (`4-bit NF4`) outputs in `data/baseline/raw_outputs.jsonl` against `data/indexes/schedule` (`commit: 82a43db1b938d8fdf60103bd41f329e06c8d3651`) and `data/questions/baseline_questions.jsonl`:

| Baseline System | Metric | Historical Result | Updated Evaluation Result | Measurement Gain / Interpretation |
|---|---|---|---|---|
| **`always_answer`** (`100` answers) | **Faithfulness** | N/A *(never reported in `baseline_results.csv`; `phase1_verifier_audit.md` counted 19/100 answers w/ claims, 0 all-verified)* | **`0.0066`** (`0.66%` macro across `19/100` answers w/ claims; `0.0323` micro over `31` claims: `1` verified, `17` refuted, `13` unverifiable [`13` `FILE_UNINDEXED`]; `81` zero-claim `N/A`) | Surfaces near-zero structural support hidden when `50.0%` heuristic accuracy was reported. |
| **`always_answer`** | **Answer Relevance** | N/A | **N/A** (`evaluation_method="not_measured"`, `rubric_version="1.0"`, `0/100` human reviews) | Explicitly marks missing human-rubric score instead of fabricating values. |
| **`always_answer`** | **Answer Correctness** | `50.0%` Accuracy on Answered *(via naive substring match in `evaluate_baseline.py`)* | **N/A** (`empty_expected_facts_answers: 50`, `answered_unanswerable_answers: 50`) | Prevents unearned correctness claims when dataset lacks `expected_facts`. |
| **`always_evidence`** (`100` answers) | **Faithfulness** | N/A *(`phase1_verifier_audit.md` reported `3/10` all-verified)* | **`0.3000`** (`30.0%` macro across `10/100` answers w/ claims; `0.2727` micro over `11` claims: `3` verified, `2` refuted, `6` unverifiable [`2` `FILE_UNINDEXED`]; `90` zero-claim `N/A`) | Quantifies RAG grounding improvement over zero-shot (`0.3000` vs `0.0066`) while exposing `90%` extraction gaps. |
| **`always_evidence`** | **Answer Relevance** | N/A | **N/A** (`not_measured`) | Separated from Faithfulness cleanly. |
| **`always_evidence`** | **Answer Correctness** | `50.0%` *(substring heuristic)* | **N/A** (`empty_expected_facts_answers: 50`) | Requires structured `expected_facts` (`phase2_benchmark_v1.jsonl` or future dataset). |
| **`threshold_gate`** (`13` answers, `87` abstained) | **Faithfulness** | N/A *(`phase1_verifier_audit.md`: `2/13` answers w/ claims)* | **`0.0000`** (`0.0%` macro across `2/13` answers w/ claims; `0` verified, `0` refuted, `2` unverifiable; `11` zero-claim `N/A`) | **Critical diagnostic gain:** Historical `baseline_results.csv` claimed **`100.0%` Accuracy on Answered**, while the new Faithfulness evaluator shows `0/2` verified claims and `11` unextracted answers. |
| **`threshold_gate`** | **Answer Relevance** | N/A | **N/A** (`not_measured`, `unanswered_or_abstained_cases: 87`) | Keeps `87` abstentions separate from generated answers. |
| **`threshold_gate`** | **Answer Correctness** | `100.0%` *(substring heuristic)* | **N/A** (`empty_expected_facts_answers: 13`) | Eliminates inflated correctness claim on unannotated questions. |

---

## 2. Phase 2 Mock & Pre-P0 RL Validation Comparison (`phase2_benchmark_v1.jsonl`)

### 2.1 Phase 2 Mock Baseline Replay (`evaluate_phase2.py`, `split=all`, `n=60`: `35` answerable, `25` traps)

| Metric | Historical Result (`benchmark_scoring.py` v0) | Updated Evaluation Result (`llm_only` / `retrieval_llm`, `MockLLM`) | Updated Evaluation Result (`fixed_verifier`, `MockLLM`) |
|---|---|---|---|
| **Faithfulness** | N/A *(only `unsupported_claim_rate` when claims > 0)* | **N/A** (`not_measured` — `0/60` answers yielded claims; `claim_extraction_coverage = 0.0`) | **N/A** (`total_answers = 0`, `abstained_answers = 60`) |
| **Answer Relevance** | N/A *(only binary `AnswerReview.correct` schema)* | **N/A** (`not_measured`, `0` rubric reviews) | **N/A** (`not_measured`, `unanswered_or_abstained_cases = 60`) |
| **Answer Correctness** | N/A *(only binary `structural_answer_accuracy = 0.0` / `claim_recall = 0.0`)* | **`0.0`** (`0/35` answerable matched `expected_facts`; `25` traps excluded from correctness numerator) | **N/A** (`0` generated answers, `abstained_answers = 60`) |

### 2.2 Historical RL Validation Checkpoint Replay (`artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt`, `split=validation`, `n=12`, `MockLLM`)

| Metric | Historical Result (`reports/rl_evaluation_results.csv`) | Updated Evaluation Result (`scripts/evaluate_rl.py --mock`, all $\lambda \in [0.25, 5.0]$) | Measurement Improvement |
|---|---|---|---|
| **Faithfulness** | N/A | **N/A** (`total_answers = 0`, `abstained_answers = 12`) | Previously omitted completely; now distinguished from `100%` or `0%`. |
| **Answer Relevance** | N/A | **N/A** (`not_measured`, `unanswered_or_abstained_cases = 12`) | Ready to accept `--relevance-reviews` `0..4` rubric JSONL. |
| **Answer Correctness** | N/A *(`evaluate_rl.py` previously awarded `100%` accuracy for any answer on an answerable case)* | **N/A** (`0` generated answers, `abstained_answers = 12`, `unanswerable_answers = 5`) | Fixes `FIN-08`: when live Qwen answers questions, correctness now requires real `_matches_fact()` verification against `expected_facts`. |

---

## 3. Conclusions
1. **Exposed False-Confidence Metrics:** The updated evaluator caught two historical reporting blind spots without changing any model:
   - `threshold_gate` (`100.0%` historical accuracy on `n=13` answered) had **`0.0` Faithfulness** (`0/2` verified claims; `11` unextracted).
   - `scripts/evaluate_rl.py` previously inflated accuracy via `if case.answerable: correct_answers += 1` without checking extracted claims or `expected_facts`.
2. **Explicit Separation of `N/A` vs Zero vs Abstention:** Zero-claim extraction failures (`81`–`90%` in unconstrained Phase 1 Qwen outputs, `100%` in Phase 2 `MockLLM`), missing human Answer Relevance reviews (`not_measured`), and abstentions are never masked as `100%` Faithfulness or `0%` Correctness.

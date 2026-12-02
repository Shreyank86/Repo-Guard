# RepoGuard RAG Generation Evaluation Metrics (v1.0)

**Module:** `src/repoguard/evaluation/generation_metrics.py`  
**Metrics Version:** `1.0.0` | **Evaluation Code Version:** `1.0.0` | **Relevance Rubric Version:** `1.0`

---

## 1. Metric Definitions & Formulas

### 1.1 Faithfulness (Automated via Existing Verifier)
Measures whether structural claims in a generated (non-abstained) answer are supported by the repository index using the existing AST claim extractor (`claim_extractor.py`) and verifier (`verifier.py`).

- **Per-answer Faithfulness** (when `evaluated_claims > 0`):
  $$\text{Faithfulness}(a) = \frac{\text{Verified Claims}(a)}{\text{Evaluated Claims}(a)}$$
- **Dataset-level Mean Faithfulness:** arithmetic mean of $\text{Faithfulness}(a)$ across generated answers with `evaluated_claims >= 1` (`micro_faithfulness = sum(verified) / sum(evaluated_claims)` is also reported).
- **Edge-case rules:**
  - Abstentions are excluded (`abstained_answers`) and never penalized as unfaithful.
  - Empty answers and non-empty answers yielding **0 extracted claims** record `score = None` (`N/A`), **never `1.0`**, and count toward `answers_with_zero_claims` and `claim_extraction_failures`.
  - `UNVERIFIABLE` claims remain in the denominator (`evaluated_claims`) and are never counted as verified; non-Python/README claims failing via `ReasonCode.FILE_UNINDEXED` are counted explicitly in `unindexed_or_doc_claims`.
  - `REFUTED` and `UNVERIFIABLE` counts are kept strictly separate.

### 1.2 Answer Relevance (Human-Reviewed 0–4 Rubric / Modular Protocol)
Measures whether the generated answer directly addresses the user's question (`RelevanceEvaluator` protocol; default implementation `HumanReviewedRelevanceEvaluator`).

| Score | Rubric Meaning (`v1.0`) |
|---|---|
| `0` | Completely irrelevant |
| `1` | Mostly irrelevant |
| `2` | Partially relevant |
| `3` | Relevant |
| `4` | Directly and completely answers the question |

- **Mean Answer Relevance:** arithmetic mean of rubric scores in `[0.0, 4.0]` over evaluated non-abstained answers (`None` / `N/A` with `evaluation_method="not_measured"` if no reviews are provided — never substituted with cosine similarity or fabricated scores).
- **Reported fields:** `mean_answer_relevance`, `score_distribution` (`0`–`4`), `evaluated_answers`, `unanswered_or_abstained_cases`, `missing_relevance_reviews`, `evaluation_method`, and `rubric_version`.

### 1.3 Answer Correctness (Automated via `expected_facts`)
Measures factual completeness on **answerable, non-abstained** cases against `BenchmarkCase.expected_facts` using canonical `_matches_fact()` matching (`matches_expected_fact`).

- **Per-answer Correctness** (when `case.answerable` and `len(expected_facts) > 0`):
  $$\text{Answer Correctness}(a) = \frac{\text{Matched Expected Facts}(a)}{\text{Expected Facts}(a)}$$
- **Aggregation:** Primary `answer_correctness` is **macro-averaged** across evaluable answerable generated answers (`micro_answer_correctness = total_matched_facts / total_expected_facts` is also emitted).
- **Edge-case & classification rules:**
  - Abstentions (`abstained_answers`) and trap queries (`unanswerable_answers`) are excluded and reported separately.
  - Answerable cases with empty `expected_facts` (`empty_expected_facts_answers`) are excluded from division rather than awarded `1.0`.
  - Empty generated answers on answerable cases score `0.0` (`incorrect`).
  - Answers with any `REFUTED` (contradictory) claim are classified as `incorrect` (`contradictory=True`) and cannot count as `fully_correct`.
  - Unsupported extra claims without refutation downgrade `fully_correct` to `partially_correct`.

---

## 2. Pipeline Integration

- **`src/repoguard/evaluation/benchmark_scoring.py`:** `evaluate_predictions(..., relevance_reviews=...)` and `summarize(rows)` emit `faithfulness`, `answer_relevance`, `answer_correctness`, `claim_extraction_coverage`, `total_answers`, `evaluated_answers`, `abstained_answers`, `unanswerable_answers`, `evaluation_status`, and detailed diagnostics alongside all historical Phase 2 summary metrics.
- **`scripts/evaluate_phase2.py`:** Accepts `--relevance-reviews <jsonl>` and writes reproducibility metadata (`evaluation_code_version`, `metric_implementation_version`, `relevance_rubric_version`, `repository_commits`, `index_ids`, `git_commit`, `evaluation_date`).
- **`scripts/evaluate_rl.py`:** Fixes historical `case.answerable` accuracy inflation (`FIN-08`), evaluates live/mock policy drafts via `evaluate_generation()`, accepts `--relevance-reviews` and `--output-json`, and leaves the RL reward function, `StateVector`, transitions, and retrieval ranking completely untouched.

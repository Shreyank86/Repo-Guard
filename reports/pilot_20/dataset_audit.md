# RepoGuard — Training Dataset Audit (READ-ONLY)

**Audit Date:** December 2, 2026  
**Audit Mode:** Strictly Read-Only (zero datasets, source files, configs, or checkpoints modified).

---

## 1. Executive Summary

RepoGuard's current RL training dataset (`phase2_benchmark_v1.jsonl` `train` split) has **36 unique cases** across 3 repositories (`schedule`, `python-dotenv`, `cachetools`), with **12 validation** (`python-tabulate`) and **12 held-out test** (`requests`) cases. While ground-truth quality and zero-leakage repository isolation are strong, **36 training questions** is small for deep RL generalization and requires multi-epoch sampling across `risk_lambda` to generate enough transitions (`batch_size=32`, `target_update_interval=100`).

---

## 2. Dataset Inventory

| Dataset | Path | Size | Rows | Intended Purpose |
|---|---|---|---|---|
| **Phase 2 Benchmark v1** | `data/questions/phase2_benchmark_v1.jsonl` | `41,315 B` | `60` | Primary RL training (`36`), validation (`12`), and held-out test (`12`). |
| **Phase 1 Baseline** | `data/questions/baseline_questions.jsonl` | `43,417 B` | `100` | Phase 1 `schedule`-only baseline (`50` answerable, `50` traps); not split. |
| **Pilot 20 Manifest** | `data/pilot/pilot_20_questions.jsonl` | `13,948 B` | `20` | Stratified pilot subset (`10` answerable, `10` unanswerable) from Phase 2. |
| **Retrieval Benchmark v1** | `data/retrieval/retrieval_benchmark_v1.jsonl` | `368,630 B` | `757` | Retrieval-only evaluation (`577` dev, `180` test); no `expected_facts` or `answerable`. |

---

## 3. Composition Tables

### `phase2_benchmark_v1.jsonl` (`60` rows, `0` duplicates, `0` malformed)
- **Splits:** `train=36` (`schedule`, `python-dotenv`, `cachetools`), `validation=12` (`python-tabulate`), `test=12` (`requests`).
- **Answerability:** `35` `answerable=True`, `25` `answerable=False`.
- **Expected Facts:** `30` cases with `1` fact, `5` cases with `2` facts (`multi_hop`), `25` cases with `0` facts (`answerable=False`).
- **Question Types (11):** `definition` (10), `parameter` (5), `file` (5), `import` (5), `call` (5), `multi_hop` (5), `near_miss` (5), `wrong_path` (5), `wrong_parameter` (5), `ambiguous` (5), `out_of_scope` (5).

### `pilot_20_questions.jsonl` (`20` rows, `0` duplicates)
- **Splits:** `train=16`, `validation=2`, `test=2` (diagnostic pilot subset only).
- **Answerability:** `10` `True`, `10` `False`.
- **Repos:** `schedule=11`, `python-dotenv=3`, `cachetools=2`, `python-tabulate=2`, `requests=2`.

### `retrieval_benchmark_v1.jsonl` (`757` rows, `744` unique queries, `13` duplicate queries)
- **Types:** `symbol_lookup=300`, `callers=228`, `docstring=179`, `baseline_q=50`.
- **Note:** `answerable` and `expected_facts` are not present (retrieval-only).

---

## 4. Question Diversity Analysis

- **Covered in `phase2_benchmark_v1.jsonl`:** Symbol/class/function lookup (`definition`), parameter signatures (`parameter`), call relationships (`call`), file/module existence (`file`, `import`), multi-hop (`multi_hop`), missing/near-miss symbols (`near_miss`), wrong paths (`wrong_path`), wrong parameters (`wrong_parameter`), ambiguous (`ambiguous`), and out-of-scope (`out_of_scope`).
- **Missing / Unrepresented Categories:** Non-`.py` documentation/Markdown/README questions, configuration/dependency-file questions (`pyproject.toml`, `requirements.txt`), and conflicting-evidence questions.

---

## 5. Ground-Truth Quality & Leakage Assessment

- **Schema & Facts:** All 60 `phase2_benchmark_v1.jsonl` cases pass `BenchmarkCase` Pydantic validation (`load_benchmark()`), with `0` duplicate questions and `0` missing fields.
- **Train/Val/Test Leakage:** `phase2_benchmark_v1.jsonl` has **zero repository overlap** across `train` (`schedule`, `python-dotenv`, `cachetools`), `validation` (`python-tabulate`), and `test` (`requests`).
- **Pilot Subset Caveat:** `pilot_20_questions.jsonl` intentionally draws `2` validation and `2` test cases for the 20-question engineering pilot and must **never** be used as a training set for a held-out test evaluation.

---

## 6. RL Training Suitability

- **State & Action Coverage:** `RepoGuardEnv` exposes all 6 actions via `valid_action_mask()` without requiring separate per-action question labels (`SEARCH` -> `INSPECT` -> `VERIFY` -> `ANSWER_WITH_EVIDENCE` / `ABSTAIN` arise naturally from environment transitions).
- **Episode Length & Transition Budget:** With `max_steps=4`, episodes take `1–4` steps. In `pilot20_live_run2`, 20 episodes produced `37` transitions (`~1.85` steps/episode).
- **Multi-Epoch Reuse & Stochasticity:** `train_agent.py` samples `train` cases repeatedly with `risk_lambda ~ LogUniform(0.25, 5.0)`, creating diverse `(StateVector, risk_lambda)` pairs across epochs. However, **36 unique training questions** means policy generalization across unseen repositories/structures is limited unless expanded.

---

## 7. Recommended Improvements

1. **Keep Splits Strict:** Use `phase2_benchmark_v1.jsonl` `train` (`36` cases) for training, `validation` (`12` cases) for tuning, and `test` (`12` cases) untouched for final held-out evaluation.
2. **Add Missing Categories:** Expand future benchmarks with non-`.py` documentation/README, config/dependency, and conflicting-evidence cases.
3. **Train for Sufficient Episodes:** Even on 36 training cases, run multi-epoch training (`>= 100–200+` episodes) so `replay_buffer` (`batch_size=32`) and `target_update_interval=100` operate as designed.

---

## 8. Five Most Important Findings

1. **Zero Leakage in Phase 2 Benchmark:** `phase2_benchmark_v1.jsonl` cleanly isolates `train` (36), `validation` (12), and `test` (12) by repository with `0` duplicates.
2. **Small Training Set Size (`36` cases):** `36` unique training questions is small for deep RL generalization and relies on `risk_lambda` resampling across epochs.
3. **Missing Documentation & Config Categories:** Non-`.py` docs (`README.md`) and config/dependency questions are absent from `phase2_benchmark_v1.jsonl`.
4. **Pilot Manifest Crosses Splits:** `pilot_20_questions.jsonl` includes `2` validation and `2` test cases for diagnostic validation and must not be used for generalizable training.
5. **20-Episode Horizon Is Too Short:** At `~1.85` steps/episode, 20 episodes yield `~37` transitions (`6` updates, `0` target syncs under `batch_size=32`, `target_update_interval=100`).

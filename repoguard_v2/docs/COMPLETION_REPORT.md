# RepoGuard 2.0: final completion report (2026-12-02)

> **Update 2026-12-05:** the Qwen2.5-Coder-3B run has now been executed. Its results are in `docs/results.md` (Part A) and `docs/results_qwen/`. Several simulated conclusions in this report do **not** hold for Qwen. Hallucination is 8.4% for DQN at λ = 1, not under 0.5%, and the rule-based controller beats DQN at λ ≥ 1. This report is otherwise kept as the record of the simulated milestone run.

**Bottom line.** Milestones M1–M11 are implemented and run end to end on CPU, and all 79 tests pass. Every controller result in this report was produced with a **SIMULATED generator**, a deterministic rule-based stand-in for the LLM, because this machine has no GPU. The Qwen2.5-Coder-3B integration and the Colab notebook are written but have **not been executed**, so no real-LLM result is claimed anywhere.

**Constraints respected.**
- v1 code, data and results are untouched; v1's retrieval benchmark was only read.
- All new work lives in `repoguard_v2/` on branch `repoguard-v2`.
- Nothing was committed or pushed.
- Every run went to a new folder, so no result was overwritten.

## 1. Milestone status

| # | Milestone | Status | Evidence |
|---|---|---|---|
| M1 | Foundation: config, logging, seeding, manifests | ✅ Done | `config.py`, `experiments/manifest.py`, tests |
| M2 | Ingestion + AST parsing | ✅ Done | 10 pinned repositories indexed, 0 parse errors |
| M3 | Chunking + index store | ✅ Done | `indexing/`, persisted indexes |
| M4 | Hybrid retrieval + evaluation | ✅ Done | `outputs/runs/m4_retrieval/` (dev and test) |
| M5 | LLM layer: simulated / Qwen NF4 / cached | ✅ Simulated and cached run. ✅ Qwen NF4 run on 2026-12-05 (Colab T4, batched greedy; `docs/results_qwen/`) | `llm/backends.py`, `notebooks/colab_generate_qwen.ipynb` |
| M6 | Claim extraction, AST verifier, benchmark | ✅ Done | 433 questions, audit found 0 failures |
| M7 | 32 risk features, leakage test, feature report | ✅ Done | `outputs/runs/m7_features/` |
| M8 | Environment, reward, reward check, baselines, DQN, REINFORCE | ✅ Done; check passed | `outputs/runs/m8_reward_simulation*/` |
| M9 | Training: 5 seeds per algorithm, validation selection, collapse detection | ✅ Done | `outputs/runs/m9_m10_main/` |
| M10 | Metrics, bootstrap CIs, risk–coverage, baselines vs RL, 5 ablations | ✅ Done | `report.md`, `results_test.csv`, figures |
| M11 | CLI, Colab notebook, documentation | ✅ Done. Notebook executed on 2026-12-05 (batched Qwen generation on a Colab T4; results in `docs/results_qwen/`) | `cli.py`, `docs/` |

## 2. Directory tree

```
repoguard_v2/
├── README.md, pyproject.toml, .gitignore
├── configs/            default.yaml (all hyper-parameters) · repos.yaml (10 pinned repositories, licences, splits)
├── src/repoguard_v2/
│   ├── ingestion/      repo_loader.py · python_parser.py
│   ├── indexing/       chunker.py · index_store.py
│   ├── retrieval/      text.py · bm25.py · dense.py · structured.py · hybrid.py · metrics.py
│   ├── llm/            prompts.py · mock.py (simulated LLM) · backends.py (simulated / Qwen / cached)
│   ├── claims/         extract.py
│   ├── verification/   verifier.py
│   ├── risk/           features.py
│   ├── benchmark/      generate.py · io.py
│   ├── controller/     outcomes.py · env.py · reward.py · simulation.py · baselines.py · dqn.py · reinforce.py · train.py
│   ├── evaluation/     metrics.py · report.py · retrieval_eval.py
│   ├── experiments/    manifest.py · run.py
│   └── analysis.py · pipeline.py · cli.py · config.py · types.py · seeding.py · logging_utils.py
├── tests/              conftest.py (mini repository) + 8 test modules
├── notebooks/          colab_generate_qwen.ipynb
├── docs/               architecture · algorithms · reward · features · methodology · results · limitations · viva · adr · COMPLETION_REPORT
├── data/               benchmark/ · generations/ · outcomes/ (3 retrieval variants) · repos/ and indexes/ (gitignored)
└── outputs/runs/       m4_retrieval · m7_features · m8_reward_simulation (2 runs) · m9_m10_main
```

## 3. Architecture

```
question → analysis → step-0 risk features ─┐
                                            ▼
          RL controller (state = 32 features incl. λ)
            SEARCH  → hybrid retrieval: BM25 + LSA + symbol + structural, fused with RRF
            INSPECT → add parent class / callers / callees of the top result
            VERIFY  → LLM draft as typed claims → AST verifier → verification features
            ANSWER | ANSWER_WITH_EVIDENCE | ABSTAIN   (terminal)
                                            ▼
  answer + claims + per-claim verdicts + evidence ids    or    "can't answer reliably (did you mean …?)"
```

### Components

| component | what it does | why it exists |
|---|---|---|
| Ingestion | Fetches each repository at a pinned commit and records every skipped file with the reason | Results must refer to fixed code, and nothing is silently dropped |
| AST parser | Extracts symbols, imports and call edges | Retrieval, verification and the benchmark take their ground truth from the code, not from an LLM |
| Chunker / index | One chunk per definition, each with a header (file, class, signature), plus a symbol table and call graph | Retrieval units match how questions are asked |
| Hybrid retrieval | BM25 (lexical), LSA (offline dense), symbol lookup (exact or near-miss), structural graph walk, fused with reciprocal-rank fusion | Each method covers what the others miss |
| LLM layer | Strict JSON output with `status: answer / insufficient_evidence` and typed claims. Every generation is cached under a hash of (prompt version, model, question, evidence) | Live runs can be replayed exactly, and the model's own refusal is not scored as a wrong answer |
| Verifier | Checks six claim types against the AST. Verdicts: VERIFIED, PARTIALLY_VERIFIED, REFUTED or UNSUPPORTED, each with a reason | An answer with zero claims is never counted as verified |
| Risk features | 32 features in [0, 1]. Retrieval and verification features stay 0 until the action that produces them has run | No label leakage (tested) and no look-ahead |
| Outcome tables | Pre-compute the three contexts a question can reach: L0 (no evidence), L1 (after SEARCH), L2 (after SEARCH + INSPECT) | The generator is frozen and greedy, so replaying these is exact and makes RL training fast |
| Environment | 6 actions, action masking, at most 4 steps; a draft's tokens are charged once per evidence level | Defines what the controller can do and what it costs |

Full detail is in `docs/architecture.md` and `docs/adr.md`.

## 4. End-to-end commands

```bash
cd repoguard_v2
.venv/Scripts/python -m pytest                       # 79 tests
R=".venv/Scripts/python -m repoguard_v2.cli"
$R fetch            # pinned repositories
$R index            # AST indexes
$R benchmark        # 433 questions + audit
$R outcomes         # retrieval + generation + verification (simulated LLM)
$R retrieval-eval   # M4
$R features         # M7
$R simulate         # M8 reward check
$R experiment       # M9/M10 (~15 min CPU)
$R ask --repo requests --question 'Which file defines the function `requests.api.get`?'
$R ask --repo requests --risk-lambda 4 --policy outputs/runs/m9_m10_main/E_dqn_seed0.pt --question '...'
$R all              # whole sequence; stops before training if the reward check fails
```

Observed `ask` behaviour:
- "Which file defines `requests.api.get`?" took SEARCH → VERIFY → ANSWER_WITH_EVIDENCE and gave `src/requests/api.py`, with the claim VERIFIED.
- "`requests.api.gett`" (a misspelling) took ABSTAIN and suggested "Did you mean: requests.api.get, …".
- A runtime question at λ = 4 took ABSTAIN.

## 5. Test results

**79 passed in ≈ 20 s** with `.venv/Scripts/python -m pytest`. The tests cover:

- **Pipeline stages:**
  - config, ingestion, AST parsing, chunking and indexing (including a regression test for `.pyi` stubs);
  - the 4 retrievers and fusion;
  - claim extraction and every verifier rule.
- **LLM layer:** the simulated, cached and replay backends.
- **Controller:**
  - feature spec and label leakage;
  - trap features;
  - grading;
  - reward thresholds;
  - environment masks and the step limit;
  - token charging;
  - baselines;
  - reward simulation;
  - DQN and REINFORCE, each required to beat always-abstain on a toy task.
- **Evaluation:**
  - metrics with zero denominators shown as N/A;
  - AURC, including the degenerate case;
  - bootstrap confidence intervals.
- **End to end:** a full mini-pipeline integration test.

Bugs found and fixed while testing:
- the verifier mis-handled built-in calls and exact-text calls;
- empty evidence was confused with direct mode;
- `.py` and `.pyi` files with the same qualified name overwrote each other;
- the symbol retriever hurt "who calls" questions (dev R@1 for callers rose from 0.05 to 0.53 after the fix);
- cached mode crashed;
- cached simulated runs were mislabelled as non-simulated;
- AURC reported 0 for fixed policies.

## 6. Actual experimental results

**Data and configuration**

| item | value |
|---|---|
| Repositories | 10 pinned. Train: schedule, python-dotenv, cachetools, toolz, humanize, python-slugify. Validation: itsdangerous, tomli. Test: python-tabulate, requests |
| Benchmark `rg2-bench-v1` | 433 questions: train 253 (154 answerable), validation 90 (57), test 90 (58). 8 answerable and 5 trap categories |
| Retrieval benchmark | v1's independently labelled set: 757 cases (577 dev, 180 test) |
| Retrieval | top-5, RRF k = 60, BM25 k1 = 1.5, b = 0.75, LSA 128 dimensions |
| Generator | `simulated-code-llm-v1`: format error rate 0.10, near-miss confusion 0.5 |
| DQN | Double DQN, MLP 32-64-64-6, lr 1e-3, batch 64, buffer 20k, ε 1.0 → 0.05 over 8k steps, target sync every 250 updates, 6,000 episodes |
| REINFORCE | MLP 32-64-64-6, lr 2e-3, entropy 0.01, baseline momentum 0.95, 6,000 episodes |
| λ | training: log-uniform in [0.25, 4]; evaluation: {0.25, 0.5, 1, 2, 4} |
| Seeds | RL 0–4; ablations 0–2 |
| Compute | CPU. ≈ 30 s per DQN run, ≈ 17–20 s per REINFORCE run, ≈ 15 min for the whole experiment |

**Retrieval, test split (180 cases)**

| config | R@1 | R@5 | MRR | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.550 | 0.825 | 0.709 | 0.734 |
| Dense LSA | 0.444 | 0.699 | 0.596 | 0.625 |
| Hybrid (all four) | 0.699 | 0.869 | 0.864 | 0.837 |
| Hybrid without dense | **0.738** | **0.892** | **0.892** | **0.860** |
| Hybrid without symbol | 0.531 | 0.846 | 0.756 | 0.755 |

**Reward check (train split)**
- The direct check passed: ABSTAIN was the best possible action on **0 of 113** questions where a correct answer was reachable, at every λ.
- My first check, which compared how often abstaining was optimal with the share of unanswerable questions, failed narrowly (0.549 against a limit of 0.541). The cause: 40 answerable questions that the simulated generator cannot answer at any evidence level. Both rules are documented.

**Feature informativeness (train split)**
- `verified_ratio` predicts a correct answer with AUROC 0.95.
- `claim_count` reaches 0.83, and the top retrieval score only 0.62.

**Training**
- **DQN:** all 5 seeds converged, with best validation reward 0.515–0.532. Seed 0's untrained network abstained on 100% of validation questions and recovered to 40% during training.
- **REINFORCE:** seeds 1–4 learned (0.458–0.552). **Seed 0 collapsed into always-abstain**; the collapse detector flagged it and it is kept in the results.

## 7. Baselines vs RL (test split, 90 questions; DQN mean ± std over 5 seeds)

**λ = 1**

| controller | coverage | accuracy among answered | hallucination | false abstention | reward |
|---|---|---|---|---|---|
| A: LLM only | 96.7% | 20.7% | 73.6% | 0.0% | −0.536 |
| B: RAG | 62.2% | 78.6% | 16.1% | 19.0% | 0.342 |
| C: RAG + verify | 44.4% | 95.0% | 0.0% | 31.0% | 0.362 |
| D: rule-based | 51.1% | 95.7% | 0.0% | 20.7% | **0.505** |
| Confidence threshold | 58.9% | 83.0% | 13.2% | 20.7% | 0.382 |
| Supervised logistic risk model | 51.1% | 95.7% | 0.0% | 20.7% | 0.462 |
| **DQN** | 50.7 ± 2.4% | 94.3 ± 1.0% | 0.4 ± 1.0% | 21.4 ± 3.8% | 0.493 ± 0.038 |
| REINFORCE | 40.4 ± 22.8% | 93.4 ± 0.5% | 0.0% | 37.2 ± 35.4% | 0.347 ± 0.348 |
| Always abstain | 0.0% | N/A (0 answered) | N/A | 100% | −0.144 |

**Mean reward across λ**

| controller | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| RAG | 0.429 | 0.400 | 0.342 | 0.225 | −0.008 |
| RAG + verify | 0.370 | 0.367 | 0.362 | 0.351 | 0.329 |
| Rule-based | 0.518 | **0.514** | **0.505** | 0.428 | 0.372 |
| Supervised | 0.399 | 0.370 | 0.462 | 0.384 | 0.329 |
| **DQN** | **0.526** | 0.510 | 0.493 | **0.466** | **0.425** |

**Ablations** (DQN, 3 seeds; reward at λ = 0.25 / 1 / 4)

| ablation | 0.25 | 1 | 4 | what it shows |
|---|---|---|---|---|
| none (full DQN) | 0.526 | 0.493 | 0.425 | reference |
| without dense LSA | 0.531 | 0.541 | 0.440 | no loss |
| without symbol lookup | 0.526 | 0.513 | 0.444 | no loss |
| without AST verification | 0.540 | 0.525 | 0.467 | no loss (see below) |
| without risk features | 0.429 | 0.342 | −0.008 | collapses to plain RAG |
| without evidence-based answering | 0.245 | 0.092 | 0.086 | fails |

**Honest conclusions**
1. Retrieval plus claim verification is what removes hallucinations: 73.6% for LLM only, 16.1% for RAG, and 0–0.4% for verifying or trap-aware controllers, with ≈ 95% accuracy among answered questions.
2. DQN learns a strong risk-aware policy without hand-written rules:
   - it beats RAG, RAG + verify, the confidence threshold and the supervised model at every λ;
   - its coverage shrinks from 56% to 48% as λ rises, as the reward intends.
3. DQN does **not** significantly beat the hand-written rule-based controller:
   - it is ahead at λ = 0.25, 2 and 4 and behind at 0.5 and 1;
   - all the gaps are within noise.
4. With the simulated generator, the controller needs neither VERIFY nor INSPECT:
   - the question features already catch the risky cases;
   - INSPECT never changed an outcome on any of the 433 questions.

## 8. Research contribution

1. Answers are broken into typed claims, and each claim is checked against the program's syntax tree. Supported (decided by the verifier) is kept separate from correct (decided by gold labels).
2. The reward comes from decision theory: answer only when P(correct) > (λ − 0.5)/(1 + λ). λ is part of the controller's state, so one controller covers the whole range of risk settings.
3. A check runs before training to make sure the reward does not make abstaining optimal, which was v1's failure. Collapse detection runs during training.
4. The evaluation is honest:
   - strong non-RL baselines;
   - splits by repository;
   - every rate reported with its denominator, and N/A when there is none;
   - bootstrap CIs, seed variance and ablations;
   - every result labelled with the generator that produced it.

## 9. Limitations and incomplete work

1. **No real-LLM results.** Qwen is implemented but never run; the simulator's error rates were chosen, not measured.
2. **INSPECT and VERIFY are not useful to the controller under the simulator.** The open question is whether they help with a real LLM.
3. **No behaviour questions and no human audit of the benchmark.** Python only.
4. **Small test set.** 90 questions from 2 repositories, so the CIs are wide (for example, coverage for the rule-based controller is [0.42, 0.60]).
5. **Possible template cues.** Questions come from templates, so the controller may learn those patterns; free-form user questions are untested.
6. **REINFORCE is seed-sensitive.** One collapse in 5 seeds; possible fixes are listed but not implemented.
7. **Results are not in git.** `outputs/runs/` is gitignored, so result folders will not be committed unless that rule changes.

## 10. Local and Colab instructions

**Local (Windows):**
1. Use the existing virtual environment, `repoguard_v2/.venv`. To recreate it:
   ```bash
   python -m venv .venv --system-site-packages
   .venv/Scripts/python -m pip install -e . --no-deps
   ```
2. Run the commands in section 4.

**Colab (GPU):**
1. Open `notebooks/colab_generate_qwen.ipynb` and choose a T4 runtime.
2. Supply the code: either push the branch and set `BRANCH_URL`, or upload a zip of `repoguard_v2/`.
3. Run all cells. The notebook fetches and indexes the repositories, builds the benchmark, does a smoke test, generates with Qwen into `data/generations` and `data/outcomes`, and lets you download the artifacts.
4. Train and evaluate from the saved outputs:
   ```bash
   $R experiment --set llm.backend=cached --set 'llm.cached_model_id="Qwen/Qwen2.5-Coder-3B-Instruct@main:nf4"'
   ```

Interrupted generation resumes from the cache. The ≈ 45–90 min run time is an estimate, not a measurement.

## 11. Simple explanation for professors

AI coding assistants confidently invent functions, files and parameters that don't exist. RepoGuard makes the assistant show its work:
- every fact in an answer becomes a small claim, such as "`get` is defined in `api.py`";
- a checker built from the program's own structure confirms or refutes each claim;
- a small learned controller decides whether to look up code, check a draft, answer or decline;
- the user sets a caution dial, λ.

Tested on 10 open-source projects, including trick questions about things that don't exist, plain retrieval-augmented answering hallucinated in 16% of its answers. With the simulated LLM, RepoGuard's controllers stayed under 0.5%. **With the real Qwen2.5-Coder-3B this does not hold:** LLM only hallucinated in 69% of its answers and RAG in 35%. The hand-written controller reached 0% at 48% coverage, while the learned DQN controller reached 8% at λ = 1 and trailed the hand-written one at λ ≥ 1 (see `docs/results.md`).

## 12. Viva Q&A (full set in `docs/viva.md`)

**Why RL if the rule-based policy ties?**
RL learned an equally good policy automatically, including when to skip verification, and it adapts to λ. With the real Qwen model this did not happen: the rule-based controller beat DQN at λ ≥ 1. We do not claim RL is superior.

**What counts as a hallucination?**
An answer with a claim the verifier refutes, or any answer to a trap question. It is reported over answered questions, with the denominator.

**How are unsupported answers prevented?**
Four layers:
1. an evidence-only prompt;
2. answers must be given as typed claims;
3. AST verification of every claim (zero claims is never verified);
4. a reward that scales the penalty for wrong answers by λ.

**How do you know v1's collapse is fixed?**
- The reward check shows ABSTAIN is never optimal when a correct answer is reachable.
- Training logs record the abstain share before and after training.
- The one REINFORCE collapse was detected and reported.

**Why simulated results?**
There is no GPU. Every result file carries the generator id, and the Qwen run is prepared for Colab.

**Why do INSPECT and dense retrieval not help?**
- The simulator answers from the top chunk, so extra context never changes its answer.
- LSA is weak on identifier-heavy questions: hybrid retrieval without it scores R@5 0.892, against 0.868 with it.

**What next?**
- Run the live Qwen model.
- Add behaviour questions verified by executing tests.
- Support more languages with tree-sitter.
- Run a user study on the λ dial.

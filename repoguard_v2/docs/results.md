# Results

This file has two separate result sets. **Do not mix their numbers.**

* **Part A: real LLM.** `Qwen/Qwen2.5-Coder-3B-Instruct@main:nf4` (2026-12-05). These are the headline results.
* **Part B: simulated generator.** `simulated-code-llm-v1(fmt=0.1,conf=0.5)` (2026-12-02), a deterministic rule-based stand-in used to build and test the pipeline offline.

The setup (repositories, benchmark, splits, RL budget, selection) is the same for both; see Part B, "Setup".

# Part A: real Qwen2.5-Coder-3B (measured)

Committed copies of the reports, CSVs, figures and manifests are in `docs/results_qwen/`. The `.pt` checkpoints are not committed; locally they sit in `outputs/runs/qwen/`.

## How the run was made

* **Generation.** One Colab T4 ran Qwen2.5-Coder-3B-Instruct, 4-bit NF4, greedy decoding (temperature 0), max 256 new tokens.
  * Prompts were **batched**, with left padding.
  * There were 1,936 unique prompts: the main retrieval config (BM25 + LSA + symbol + structural) plus the `no_dense` and `no_symbol` retrieval ablations.
  * Batched greedy decoding with left padding may differ slightly from one-at-a-time decoding because padding changes the floating-point arithmetic. We treat its outputs as *the* Qwen outputs for this run.
* **Pipeline.** `features`, `simulate` and `experiment` then ran on those cached generations (`llm.backend=cached`).
* **Code state.** The manifests show commit `10285eb` on `repoguard-v2` with `dirty: True` (14 uncommitted files). The only uncommitted files were a Colab helper script and data symlinks that the run added to the cloned code.

## Reward gate on Qwen (M8, train split)

* **Passed.** ABSTAIN is oracle-optimal on 0 of the 102 questions where a correct answer is reachable, at every λ.
* The strict proxy rule fails, as it did with the simulator.
* Always-ABSTAIN returns −0.109.
* The best fixed strategy is now SEARCH → INSPECT → ANSWER_WITH_EVIDENCE. It returns 0.245 at λ = 0.25 but only −0.056 at λ = 1.
* At λ ≥ 2, plain ABSTAIN is the best *fixed* strategy. Only a state-dependent policy beats it.
* Qwen is harder than the simulator: correct answers are reachable for 102 questions (simulator: 113).

## Features on Qwen (M7, train split)

* `verified_ratio` still predicts a correct answer, but less strongly: AUROC 0.80 (simulator: 0.95).
* `draft_abstained` (AUROC 0.30 for answerable) and `near_miss_similarity` (0.33) are the strongest signals that a question is unanswerable.
* **INSPECT matters with Qwen.** The answer with more context (L2) differs from the L1 answer on 232 of 433 questions. With the simulator they never differed.

## Controller comparison on Qwen (test split, 90 questions, λ = 1)

RL rows are mean ± std over 5 seeds. Coverage = answered / 90; hallucination = hallucinations / answered.

| policy | coverage | acc. among answered | hallucination | false abstention | reward |
|---|---|---|---|---|---|
| A LLM only | 93.3% | 19.1% | **69.0%** | 0.0% | −0.505 |
| B RAG | 82.2% | 52.7% | **35.1%** | 0.0% | 0.094 |
| C RAG + verify | 62.2% | 69.6% | 23.2% | 25.9% | 0.170 |
| **D rule-based** | 47.8% | **90.7%** | **0.0%** | 25.9% | **0.431** |
| confidence threshold | 42.2% | 60.5% | 26.3% | 50.0% | 0.021 |
| supervised logistic | 61.1% | 70.9% | 21.8% | 24.1% | 0.198 |
| DQN (RL) | 54.9 ± 2.9% | 78.7 ± 3.7% | 8.4 ± 2.7% | 14.8 ± 4.5% | 0.403 ± 0.019 |
| REINFORCE (RL) | 61.6 ± 18.1% | 61.8 ± 24.2% | 23.3 ± 25.6% | 13.5 ± 9.5% | 0.176 ± 0.384 |
| always abstain | 0.0% | N/A | N/A | 100% | −0.144 |

**Mean reward across λ (test):**

| policy | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| B RAG | 0.344 | 0.261 | 0.094 | −0.239 | −0.906 |
| C RAG + verify | 0.291 | 0.251 | 0.170 | 0.009 | −0.313 |
| **D rule-based** | 0.460 | **0.451** | **0.431** | **0.414** | **0.381** |
| supervised logistic | 0.314 | 0.231 | 0.198 | 0.303 | 0.170 |
| DQN | **0.484** ± 0.014 | 0.450 ± 0.009 | 0.403 ± 0.019 | 0.362 ± 0.024 | 0.296 ± 0.044 |
| REINFORCE | 0.341 ± 0.186 | 0.286 ± 0.252 | 0.176 ± 0.384 | −0.030 ± 0.661 | −0.403 ± 1.138 |

**DQN hallucination rate by λ:** 18.3% → 14.0% → 8.4% → 4.5% → 2.4%. The rule-based controller stays at 0.0% throughout.

### What holds up on real Qwen, and what does not

1. **Holds: retrieval roughly halves hallucinations.** LLM only hallucinates in 69.0% of its answers, and RAG in 35.1% (simulator: 73.6% → 16.1%). RAG is still far worse on Qwen than on the simulator.
2. **Does not hold: "verification removes hallucinations".**
   * RAG + verify still hallucinates in 23.2% of its answers (simulator: 0.0%).
   * Only the rule-based controller reaches 0% (at 47.8% coverage).
   * DQN reaches 8.4% at λ = 1 and falls to 2.4% only at λ = 4.
   * The simulated claim "controllers stay under 0.5% hallucination" is **false for Qwen** for every controller except rule-based.
3. **Does not hold: "DQN matches the rule-based controller".**
   * DQN is ahead only at λ = 0.25 (0.484 vs 0.460) and ties at λ = 0.5.
   * It is behind at λ = 1, 2 and 4. The gap grows with λ: −0.028, −0.052, −0.085. At λ ≥ 2 the gap is about 2 std over seeds.
   * One cause is visible in the action logs: at λ = 1 every DQN seed sometimes answers *without evidence* (direct ANSWER on 2–14% of questions). The rule-based controller never does.
   * DQN does beat RAG, RAG + verify, the confidence threshold and the supervised model at every λ, and its coverage still shrinks as λ grows (63% → 47%).
4. **REINFORCE is unstable, as before, and worse.**
   * Seeds 0 and 1 were flagged for collapse during training and then recovered.
   * Seed 3 never recovered. Its best validation reward was −0.144, which equals the always-ABSTAIN value.
   * On test, the seed-3 checkpoint answered *every* question directly (ANSWER on 100%). It hallucinated in 69.0% of answers, scored a reward of −0.51 at λ = 1, and accounts for most of REINFORCE's ±0.38 std.
   * Why a policy that abstained on validation behaves this way on test has **not** been investigated.
   * The other four seeds score 0.28–0.40 at λ = 1, around or below DQN's mean of 0.403.
5. **INSPECT now matters.** It changes the answer on 232 of 433 questions, and SEARCH → INSPECT → ANSWER_WITH_EVIDENCE is the best fixed strategy. The simulated finding "INSPECT is never useful" does not carry over.

### Ablations on Qwen (DQN, 3 seeds, test, mean reward)

| ablation | λ = 0.25 | λ = 1 | λ = 2 | λ = 4 | reading |
|---|---|---|---|---|---|
| full DQN (5 seeds) | 0.484 | 0.403 | 0.362 | 0.296 | |
| no_dense | 0.489 | 0.411 | 0.398 | 0.292 | no loss: LSA dense retrieval still adds nothing |
| no_symbol | 0.488 | 0.415 | 0.398 | 0.304 | no loss at controller level, although symbol retrieval matters for retrieval (M4) |
| no_ast_verification | 0.499 | 0.391 | 0.305 | 0.245 | small loss at λ ≥ 1 (−0.012, −0.057, −0.051); hallucination at λ = 1 rises 8.4% → 12.1% |
| no_risk_signals | 0.311 | 0.063 | −0.173 | −0.167 | collapses: plain RAG at low λ, always-abstain at λ ≥ 2 |
| no_evidence_answering | 0.231 | 0.028 | 0.030 | 0.031 | answering from memory fails |

* The `no_dense` and `no_symbol` rows were trained on outcome tables regenerated with Qwen for those retrieval configs. They are real ablations, not reuses of the main table.
* Both score slightly *higher* than full DQN at λ = 1 and λ = 2. The differences are within seed noise (3 vs 5 seeds); do not read them as gains.
* AST verification helps the *controller* more with Qwen than with the simulator, but the effect is modest and based on only 3 seeds.

# Part B: simulated generator (measured; NOT a real LLM)

All controller numbers in this part were produced on 2026-12-02 by `repoguard2 experiment` with the generator
`simulated-code-llm-v1(fmt=0.1,conf=0.5)`, a deterministic rule-based stand-in for an LLM. They show how the
**system and controllers** behave given that generator. Several of its conclusions do **not** hold for Qwen (Part A).

Full tables: `outputs/runs/m9_m10_main/report.md`, `results_test.csv` (with denominators and 95% bootstrap CIs), `risk_coverage.png`, `training_curves.png`.

## Setup

| item | value |
|---|---|
| repositories | 10 pinned (6 train / 2 validation / 2 test), split by repository |
| benchmark | `rg2-bench-v1`: 433 questions, train 253 (154 answerable), validation 90 (57), test 90 (58) |
| retrieval | hybrid BM25 + LSA + symbol + structural, RRF, top-5 |
| RL | 6,000 episodes per run; DQN and REINFORCE × 5 seeds; ablations DQN × 3 seeds; λ ~ log-uniform [0.25, 4] |
| selection | best mean validation reward over λ ∈ {0.25, 0.5, 1, 2, 4}; test evaluated once |
| compute | CPU; ≈ 30 s per DQN run and 17–20 s per REINFORCE run; whole experiment ≈ 15 min (Qwen generation: one Colab T4) |

## Retrieval (M4, independent v1 retrieval benchmark: 577 dev / 180 test cases)

**Test split:**

| config | R@1 | R@5 | MRR | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.550 | 0.825 | 0.709 | 0.734 |
| dense_lsa | 0.444 | 0.699 | 0.596 | 0.625 |
| hybrid_all | 0.699 | 0.869 | 0.864 | 0.837 |
| hybrid_no_dense | **0.738** | **0.892** | **0.892** | **0.860** |
| hybrid_no_symbol | 0.531 | 0.846 | 0.756 | 0.755 |

Two findings:

* Symbol retrieval is the key addition. Without it, R@1 falls from 0.70 to 0.53.
* LSA dense retrieval slightly *hurts*. It is kept only so the ablation can be reported.

## Reward gate (M8, train split)

* ABSTAIN is oracle-optimal on 0 of the 113 questions where a correct answer is reachable, at every λ.
* Always-ABSTAIN returns −0.109.
* The best fixed strategy (SEARCH → ANSWER_WITH_EVIDENCE) returns 0.229 at λ = 1.
* The first (proxy) gate failed narrowly. See `docs/reward.md`.

## Controller comparison (test split, 90 questions)

The DQN row is the mean ± std over 5 seeds. For every policy, coverage = answered / 90 and hallucination = hallucinations / answered.

**λ = 1**

| policy | coverage | acc. among answered | hallucination | false abstention | reward |
|---|---|---|---|---|---|
| A LLM only | 96.7% | 20.7% | 73.6% | 0.0% | −0.536 |
| B RAG | 62.2% | 78.6% | 16.1% | 19.0% | 0.342 |
| C RAG + verify | 44.4% | 95.0% | 0.0% | 31.0% | 0.362 |
| D rule-based | 51.1% | 95.7% | 0.0% | 20.7% | **0.505** |
| confidence threshold | 58.9% | 83.0% | 13.2% | 20.7% | 0.382 |
| supervised logistic | 51.1% | 95.7% | 0.0% | 20.7% | 0.462 |
| **DQN (RL)** | 50.7 ± 2.4% | 94.3 ± 1.0% | 0.4 ± 1.0% | 21.4 ± 3.8% | 0.493 ± 0.038 |
| REINFORCE (RL) | 40.4 ± 22.8% | 93.4 ± 0.5% | 0.0% | 37.2 ± 35.4% | 0.347 ± 0.348 |
| always abstain | 0.0% | N/A (0 answered) | N/A | 100% | −0.144 |

**Mean reward across λ:**

| policy | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| B RAG | 0.429 | 0.400 | 0.342 | 0.225 | −0.008 |
| C RAG + verify | 0.370 | 0.367 | 0.362 | 0.351 | 0.329 |
| D rule-based | 0.518 | **0.514** | **0.505** | 0.428 | 0.372 |
| supervised logistic | 0.399 | 0.370 | 0.462 | 0.384 | 0.329 |
| **DQN** | **0.526** ± 0.027 | 0.510 ± 0.018 | 0.493 ± 0.038 | **0.466** ± 0.037 | **0.425** ± 0.032 |

The 95% bootstrap intervals are wide at λ = 1. For example, coverage is [0.42, 0.60] for the rule-based policy and [0.42, 0.62] for DQN seed 0.

### What the comparison shows

1. **Evidence plus verification is what removes hallucinations (simulator only; on Qwen, see Part A).**
   * LLM only: 73.6% hallucination.
   * RAG: 16.1%.
   * Any verifying or trap-aware policy: 0–0.4%, with accuracy among answered ≈ 95%.
   * This holds for the rule-based, supervised and RL controllers alike.
2. **DQN learns a good risk-aware policy without hand-written rules.**
   * It beats RAG, RAG+verify, the confidence threshold and the supervised model at every λ.
   * Its coverage shrinks as λ grows (56% → 48%), as the reward intends.
   * Its training is stable across 5 seeds (std ≤ 0.04).
   * One untrained DQN network (seed 0) abstained on 100% of validation questions and still recovered to 40% during training.
3. **DQN does not significantly beat the hand-written rule-based controller (D).** (On Qwen it is clearly behind at λ ≥ 1.)
   * DQN is ahead at λ = 0.25, 2 and 4, and slightly behind at λ = 0.5 and 1.
   * All differences are within about 1 std over seeds and well inside the bootstrap intervals.
   * The honest claim is: *RL matches a carefully hand-designed policy and adapts to λ better at high risk settings*. It is not "RL is superior".
4. **REINFORCE is unreliable here.**
   * Seed 0 collapsed into always-ABSTAIN. It was flagged by the collapse detector and reported, not removed.
   * The other 4 seeds learn (validation reward 0.46–0.55).
5. **INSPECT is never chosen.** With the simulated generator it never changes the answer (L1 = L2 on all 433 questions). With Qwen it changes 232 of 433.

## Ablations (DQN, 3 seeds, test, mean reward)

| ablation | λ = 0.25 | λ = 1 | λ = 4 | reading |
|---|---|---|---|---|
| full DQN (5 seeds) | 0.526 | 0.493 | 0.425 | |
| no_dense | 0.531 | 0.541 | 0.440 | no loss; LSA is not useful (consistent with M4) |
| no_symbol | 0.526 | 0.513 | 0.444 | no loss at controller level (with the simulator) |
| no_ast_verification | 0.540 | 0.525 | 0.467 | **no loss**: see below |
| no_risk_signals | 0.429 | 0.342 | −0.008 | collapses to plain RAG: risk features are essential |
| no_evidence_answering | 0.245 | 0.092 | 0.086 | answering only from memory fails |

**On the no_ast_verification ablation.**

* With the simulated generator, the step-0 question features (near-miss similarity, unresolved identifiers, runtime cues) plus the generator's own `insufficient_evidence` refusals already identify almost every risky case.
* VERIFY then adds cost without changing decisions.
* So, *in this simulated setting*, the controller does not need AST verification. Verification still matters for the measured outcome: the claims of every answer are verified and graded.
* With Qwen, removing AST verification costs 0.05 reward at λ ≥ 2 (Part A), so VERIFY is worth more with a real LLM, though the effect is modest.

# Results (measured; SIMULATED generator)

All controller numbers below were produced on 2026-12-02 by `repoguard2 experiment` with the generator
`simulated-code-llm-v1(fmt=0.1,conf=0.5)`, a deterministic rule-based stand-in for an LLM. They show how the
**system and controllers** behave given that generator. They are **not** results for Qwen or any real LLM, which has not been run.

Full tables: `outputs/runs/m9_m10_main/report.md`, `results_test.csv` (with denominators and 95% bootstrap CIs), `risk_coverage.png`, `training_curves.png`.

## Setup

| item | value |
|---|---|
| repositories | 10 pinned (6 train / 2 validation / 2 test), split by repository |
| benchmark | `rg2-bench-v1`: 433 questions, train 253 (154 answerable), validation 90 (57), test 90 (58) |
| retrieval | hybrid BM25 + LSA + symbol + structural, RRF, top-5 |
| RL | 6,000 episodes per run; DQN and REINFORCE × 5 seeds; ablations DQN × 3 seeds; λ ~ log-uniform [0.25, 4] |
| selection | best mean validation reward over λ ∈ {0.25, 0.5, 1, 2, 4}; test evaluated once |
| compute | CPU; ≈ 30 s per DQN run and 17–20 s per REINFORCE run; whole experiment ≈ 15 min |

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

1. **Evidence plus verification is what removes hallucinations.**
   * LLM only: 73.6% hallucination.
   * RAG: 16.1%.
   * Any verifying or trap-aware policy: 0–0.4%, with accuracy among answered ≈ 95%.
   * This holds for the rule-based, supervised and RL controllers alike.
2. **DQN learns a good risk-aware policy without hand-written rules.**
   * It beats RAG, RAG+verify, the confidence threshold and the supervised model at every λ.
   * Its coverage shrinks as λ grows (56% → 48%), as the reward intends.
   * Its training is stable across 5 seeds (std ≤ 0.04).
   * One untrained DQN network (seed 0) abstained on 100% of validation questions and still recovered to 40% during training.
3. **DQN does not significantly beat the hand-written rule-based controller (D).**
   * DQN is ahead at λ = 0.25, 2 and 4, and slightly behind at λ = 0.5 and 1.
   * All differences are within about 1 std over seeds and well inside the bootstrap intervals.
   * The honest claim is: *RL matches a carefully hand-designed policy and adapts to λ better at high risk settings*. It is not "RL is superior".
4. **REINFORCE is unreliable here.**
   * Seed 0 collapsed into always-ABSTAIN. It was flagged by the collapse detector and reported, not removed.
   * The other 4 seeds learn (validation reward 0.46–0.55).
5. **INSPECT is never chosen.** With the simulated generator it never changes the answer (L1 = L2 on all 433 questions).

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
* Whether a real LLM, which produces more subtle wrong claims than the simulator, makes VERIFY worth its cost is the key open question for the live run.

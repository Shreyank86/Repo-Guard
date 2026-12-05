# Reward design

## Definition (`controller/reward.py`, values in `configs/default.yaml`)

| event | reward |
|---|---|
| correct answer (every gold fact matched by a VERIFIED claim, nothing refuted) | +1 |
| partial answer (fraction f of gold facts, nothing refuted) | +f |
| unsupported answer (answerable, nothing matched, nothing refuted) | −0.5·λ |
| hallucination (any REFUTED claim, or any answer to an unanswerable question) | −λ |
| ABSTAIN (or model refusal) on an unanswerable question | +0.5 |
| ABSTAIN (or model refusal) on an answerable question | −0.5 |
| SEARCH / INSPECT / VERIFY | −0.02 / −0.02 / −0.03 |
| LLM tokens | −0.05 per 1,000 |

The model's own `insufficient_evidence` refusal is graded as an abstention. It is not graded as a wrong answer: v1 scored a textual "ABSTAIN" as a hallucinated answer.

## Why these numbers: λ is a decision threshold

Suppose a question is answerable and the controller estimates P(correct) = p. Then:

* answering earns p·1 + (1−p)·(−λ);
* abstaining earns −0.5.

So answering is better exactly when

    p > (λ − 0.5) / (1 + λ)

| λ | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| minimum p to answer | 0 | 0 | 0.25 | 0.5 | 0.7 |

The user's λ therefore has a precise meaning: how sure the system must be before it answers.
Retrieval and verification earn nothing by themselves. They only pay off by changing the terminal outcome, so searching when it does not help is a pure cost.

## Why v1's reward failed

In v1 a false abstention cost a fixed −0.25, while answering earned about −0.2·λ on average because extraction failures were frequent. ABSTAIN was therefore optimal in almost every state, and the trained agent learned it.

## Gate before training (`controller/simulation.py`)

For every training question and every λ, all valid action sequences (15–25 per question) are replayed exactly. The report (`outputs/runs/m8_reward_simulation*/`) lists:

* the oracle (best possible) strategy per question;
* the mean return of competing strategies per scenario group;
* how often ABSTAIN is oracle-optimal.

**First gate (strict proxy).** "ABSTAIN-optimal share at λ=1 ≤ unanswerable share + 0.15".

* Result on the simulated outcome tables: **failed** narrowly (0.549 vs 0.541).
* Diagnosis: all 40 excess questions are answerable questions for which **no** action sequence produces a correct answer, because the generator fails at every evidence level. Abstaining is genuinely the best response there, so the proxy confused generator failure with reward bias.

**Gate used.** This tests the bias directly. All three conditions must hold:

1. ABSTAIN is never oracle-optimal when a correct answer is reachable;
2. ABSTAIN is not the best fixed strategy for λ ≤ 1;
3. the ABSTAIN-optimal share is below 0.9 at every λ.

Result: **passed**. ABSTAIN was optimal on 0 of the 113 questions with a reachable correct answer, at every λ. Both rules and both results are kept in the run report.

# Algorithms

## 1. Retrieval

**BM25** scores chunk *d* for query *q* as
Σ_t IDF(t) · tf(t,d)(k1+1) / (tf(t,d) + k1(1 − b + b·|d|/avgdl)), with k1 = 1.5 and b = 0.75.
Tokens are whole identifiers plus their snake_case / camelCase parts (`run_pending` → `run_pending`, `run`, `pending`).

**Dense (LSA).** A TF-IDF matrix is factorised with truncated SVD (128 dimensions). Queries are folded into
the same space and compared by cosine similarity. It runs offline with numpy, and needs no model download.
A sentence-transformer encoder can be plugged in (`retrieval.dense.backend`).

**Symbol retrieval.** Identifiers in the question are resolved against the symbol table:

* An exact match scores 1/√(number of matches).
* A close misspelling (difflib ratio ≥ 0.75) scores 0.8 × similarity.
* For "who calls X" questions it returns nothing. X's own definition is the wrong evidence there; the callers are what is needed.

**Structural retrieval** follows the code graph from the named symbol:

* its callers (for "who calls"),
* its callees (for "what does X call"),
* import statements (for import questions),
* the parent class,
* chunks in files named in the question.

**Fusion.** Reciprocal-rank fusion is Σ_m 1/(60 + rank_m(d)), normalised by its maximum, so the final score lies in [0, 1].
RRF needs no score calibration between methods. Duplicate windows of the same definition (`#part`) are merged.
Test files are excluded unless the question mentions tests.

## 2. Claim verification

| claim type | VERIFIED when | REFUTED when |
|---|---|---|
| defined_in(symbol, file) | the symbol resolves and one definition is in that file | the symbol exists but not in that file, or it does not exist |
| exists(symbol) | it resolves | it does not |
| file_exists(file) | the path (or a unique suffix of it) is indexed | it is not |
| imports(file, name, module) | an import record in that file matches | the file exists but has no such import |
| has_parameter(symbol, p) | p is in the signature (for a class, in `__init__`) | the signature lacks p |
| calls(symbol, callee) | a resolved call edge matches, or the exact call text matches | no edge matches |

* PARTIALLY_VERIFIED: only the bare name matches.
* UNSUPPORTED: the call may be dynamic (an attribute call on an unknown object, or a call through a parameter), so static analysis cannot decide.

## 3. Reinforcement learning

### The problem as an MDP

* **State:** 32 features in [0, 1], listed in `docs/features.md`, including λ.
* **Actions:** SEARCH, INSPECT, VERIFY, ANSWER, ANSWER_WITH_EVIDENCE, ABSTAIN.
* **Transitions:** deterministic given the question, replayed from the outcome table.
* **Reward:** small step costs, plus a terminal reward from the graded outcome (`docs/reward.md`).
* **Episode length:** at most 4 steps. Invalid actions are masked: INSPECT needs SEARCH first, VERIFY runs at most once per evidence level, and only terminal actions are allowed at the last step.

### How the RL learns (intuition)

The controller starts with no idea which features matter. It tries action sequences on training questions, sees the reward, and adjusts. Over thousands of episodes it learns rules such as:

* "If the named symbol does not resolve but a similar one exists, abstaining pays off."
* "After VERIFY, if every claim is verified, answering pays off."

λ is part of the state, so one network learns a whole family of policies:

* low λ: answer more readily;
* high λ: demand stronger evidence.

### Double DQN (`controller/dqn.py`)

The network learns Q(s, a), the expected return of taking action a in state s and acting well afterwards.

* **Action selection:** ε-greedy over valid actions. ε falls from 1.0 to 0.05 over 8,000 steps.
* **Replay buffer:** transitions (s, a, r, s′, done, mask′) are stored (20,000 capacity) and replayed in random mini-batches of 64.
* **Target:** y = r + γ · Q_target(s′, argmax_{a′ valid} Q_online(s′, a′)). The online network picks a′ and a slowly-updated copy (synced every 250 updates) evaluates it. This reduces the over-estimation of plain DQN.
* **Loss and optimiser:** Huber loss, Adam (lr 1e-3), gradient clipping at 10. The network is an MLP 32 → 64 → 64 → 6.

### REINFORCE (`controller/reinforce.py`)

* **Policy:** a softmax policy π(a|s) over valid actions.
* **Update:** after each episode, raise log π(a_t|s_t) in proportion to (G_t − b).
  * G_t is the return from step t.
  * b is a moving average of returns. It reduces variance without introducing bias.
* **Entropy bonus:** 0.01·H(π) keeps the policy exploring, so it does not collapse onto one action early.
* **Data use:** each episode is used once (on-policy).

### Model selection and collapse detection

* **Evaluation during training:** every 500 episodes the greedy policy is evaluated on the **validation** repositories at every λ in the grid.
* **Checkpoint choice:** the checkpoint with the best mean validation reward is kept. Checkpoints where the controller abstains on ≥ 95% of questions are never selected.
* **Untrained check:** the same statistic is logged for the untrained network, because v1's fresh network already chose ABSTAIN on 1,995 of 2,000 random states.
* **Test split:** used only once, for the final comparison.

## 4. Baselines

* **A, LLM only:** answer without retrieval.
* **B, RAG:** SEARCH, then answer.
* **C, RAG + verify:** SEARCH, VERIFY, then answer only if every claim is verified.
* **D, rule-based:** hand-written trap rules on the step-0 features, then C, with a λ-dependent verified-ratio threshold.
* **Confidence threshold:** after SEARCH, answer if the top fused retrieval score ≥ τ(λ). τ is tuned per λ on the training split.
* **Supervised risk model:** logistic regression on the same features (after SEARCH + VERIFY), predicting "L1 answer correct". It answers if the prediction exceeds the reward's decision threshold. This is the strongest non-RL alternative, and the RL controller must beat it to justify RL.
* **Always abstain:** reference point.

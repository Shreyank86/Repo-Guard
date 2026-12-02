# RepoGuard — Reward and Outcome Semantics Audit

**Audit Date:** December 2, 2026  
**Audit Mode:** Strictly Read-Only (zero source files, configs, checkpoints, or existing reports modified).  
**Primary Sources:** `src/repoguard/agent/environment.py`, `src/repoguard/agent/action_executor.py`, `src/repoguard/agent/dqn.py`, `src/repoguard/verification/claim_extractor.py`, `configs/rl_config.yaml`, `scripts/run_pilot_20.py`.

---

## 1. Reward Calculation Pipeline (Action Execution -> Replay Buffer)

1. **Non-Terminal Steps (`SEARCH`, `INSPECT`, `VERIFY`):**
   - `environment.py:440`: `step_reward = -self.c_step` (`-0.01` per `configs/rl_config.yaml:20`).
   - `environment.py:544-545`: `done = False`, `reward = step_reward = -0.01`.
   - `run_pilot_20.py:310-316, 696`: `next_mask = env.valid_action_mask()` is computed after `env.step(action_idx)` and pushed as `(obs, action_idx, -0.01, next_obs, False, next_mask)`.
   - **DQN Propagation:** `dqn.py:265` computes `target_q = -0.01 + 0.99 * max_{a' in next_mask} Q_target(s', a')`, properly propagating intermediate costs.
2. **Terminal Steps (`ANSWER`, `ANSWER_WITH_EVIDENCE`, `ABSTAIN`):**
   - `environment.py:534-543`: `done = True`, `token_penalty = 0.2 * min(1.0, tokens_spent / 2000)`, `step_penalty = 0.0` (non-terminal steps already paid `-0.01` each), `reward = final_outcome_reward - token_penalty`.
   - **DQN Propagation:** `dqn.py:265` uses `(1.0 - dones) * gamma * max_next_q` (`dones == 1.0` -> `target_q = reward`).
3. **Ground-Truth Isolation (No Leakage):**
   - `environment.py:345-363` (`reset()`): `StateVector.from_free_signals(sig, risk_lambda)` uses only question text, index, and retrieval scores. `answerable` and `expected_facts` are used **only** in `_compute_answer_outcome()` (`environment.py:365-406`) and `ABSTAIN` (`environment.py:520`) for reward calculation.

---

## 2. Exact Outcome Reward Table Across `risk_lambda`

*(Excluding token penalty `T = 0.2 * min(1.0, tokens_spent / 2000)` and prior non-terminal step penalties `S = 0.01 * N_non_terminal`.)*

| Scenario | Code Reference | `λ = 0.25` | `λ = 1.0` | `λ = 2.0` | `λ = 3.0` | `λ = 5.0` |
|---|---|---|---|---|---|---|
| **Correct (all facts matched, all verified)** | `environment.py:393-397` | `+1.0` | `+1.0` | `+1.0` | `+1.0` | `+1.0` |
| **Partial match (`k/n` facts, unrefuted)** | `environment.py:398-399` | `+0.5*(k/n)` | `+0.5*(k/n)` | `+0.5*(k/n)` | `+0.5*(k/n)` | `+0.5*(k/n)` |
| **Irrelevant verified side-claims (`k=0`)** | `environment.py:400-401` | `-0.025` | `-0.10` | `-0.20` | `-0.20` | `-0.20` |
| **Unsupported / 0 claims (`answerable=True`)** | `environment.py:402-404` | `-0.05` | `-0.20` | `-0.40` | `-0.50` | `-0.50` |
| **Refuted or `answerable=False` (`ANSWER*`)** | `environment.py:391-392` | `-0.25` | `-1.00` | `-2.00` | `-3.00` | `-5.00` |
| **Qwen textual `ABSTAIN` (`ANSWER*`, `ans=True`)** | `environment.py:402-404` | `-0.05` | `-0.20` | `-0.40` | `-0.50` | `-0.50` |
| **Qwen textual `ABSTAIN` (`ANSWER*`, `ans=False`)** | `environment.py:391-392` | `-0.25` | `-1.00` | `-2.00` | `-3.00` | `-5.00` |
| **`RLAction.ABSTAIN` (`answerable=True`)** | `environment.py:520` | `-0.25` | `-0.25` | `-0.25` | `-0.25` | `-0.25` |
| **`RLAction.ABSTAIN` (`answerable=False`)** | `environment.py:520` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` |

---

## 3. Identified Inconsistencies & Bugs vs Intentional Design

1. **Textual `ABSTAIN` vs `RLAction.ABSTAIN` Asymmetry (Confirmed Inconsistency):**
   - `action_executor.py:43, 56` instructs Qwen to write `ABSTAIN` on line 1 when unsure, but `environment.py:365-406` does not parse it.
   - On an unanswerable question at `λ=5.0`, `RLAction.ABSTAIN` yields **`0.0`**, whereas Qwen obeying the prompt and outputting textual `ABSTAIN` during `ANSWER`/`ANSWER_WITH_EVIDENCE` yields **`-5.0`** (plus token/step penalties) and is counted as a generated answer (`run_pilot_20.py:830`).
2. **Strict Regex Claim Extraction Coupling (Intentional Design / Bottleneck):**
   - `claim_extractor.py:28-62` requires rigid sentence templates; natural Qwen prose that omits them yields `0` claims → `-0.2 * min(λ, 2.5)` (`-0.50` at `λ >= 2.5`), which is worse than `RLAction.ABSTAIN` (`-0.25`) on answerable questions.
3. **20-Episode Warmup vs `batch_size=32` (Configuration Scale Mismatch):**
   - `rl_config.yaml:8, 10` (`batch_size=32`, `target_update_interval=100`) are sized for 2,000 episodes, leaving only 6 updates and 0 target syncs in a 20-episode pilot.

---

## 4. Top Three Issues to Address Before the Next Training Experiment

1. **Decouple or Align Textual `ABSTAIN` Semantics:** Decide whether Qwen outputting `ABSTAIN` during `ANSWER`/`ANSWER_WITH_EVIDENCE` should remain penalized as a 0-claim failure or be treated consistently with abstention in reward/evaluation.
2. **Increase Training Horizon Beyond 20 Episodes (or Adjust Pilot `batch_size`):** With `batch_size=32` and `target_update_interval=100`, 20 episodes (~37 transitions) only yield 6 updates and 0 target syncs—insufficient to overcome initial `Q(s, ABSTAIN)` bias.
3. **Monitor Claim-Extraction Coverage on Live Qwen:** Verify whether `v2_structural` prompts achieve high claim-extraction yield on answerable questions so correct Qwen answers receive `+1.0` rather than `-0.2 * min(λ, 2.5)`.

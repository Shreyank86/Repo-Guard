# RepoGuard — Complete RL Pipeline Audit (Read-Only)

**Audit Date:** November 30, 2026  
**Scope:** End-to-end read-only audit of the RL environment, state representation, action space, reward function, transitions, DQN/REINFORCE training, checkpoints, evaluation pipeline, and benchmark datasets.  
**Problem Statement:** Latest DQN validation evaluation (`reports/rl_evaluation_results.csv`) yields **0.0% Coverage**, **100.0% Correct Abstention**, and **0.0% Hallucination Rate** across all six risk penalties $\lambda \in \{0.25, 0.50, 1.00, 2.00, 3.00, 5.00\}$. The agent abstains on all 12 validation questions (7 answerable + 5 adversarial traps).

---

## 1. Executive Summary

The **always-abstain collapse** is NOT caused by a single isolated bug; it is the deterministic mathematical consequence of **three compounding failures**, reinforced by severe under-training of the local checkpoint:

1. **Primary Cause — `MockLLM` + Strict Verifier Coupling Makes `+1.0` Reward Literally Unreachable (`--mock` defaults to `True`):**
   - Both `scripts/train_agent.py` (line 148) and `scripts/evaluate_rl.py` (line 82) default `--mock` to `True`, and `notebooks/01_train_colab.ipynb` (Cells 11–14) invokes both without `--no-mock`.
   - Under `MockLLM` (`src/repoguard/llm.py:47–82`), generated responses never match the rigid regex patterns of `extract_claims()` (`src/repoguard/verification/claim_extractor.py:28–62`) for the benchmark repositories.
   - Dynamic audit across all **36 training cases** and **12 validation cases** confirms that forcing `SEARCH -> ANSWER_WITH_EVIDENCE` yields **`final_outcome_reward = -0.2 * lambda` on 21/21 (100%) of answerable training cases** and `-1.0 * lambda` on 15/15 traps — **0 out of 36 training cases ever receive `+1.0`**.
   - Meanwhile, `ABSTAIN` guarantees `-0.25` on answerable cases and `0.0` on traps (expected value `-0.146` before step/token costs). Consequently, `ABSTAIN` strictly dominates `ANSWER` and `ANSWER_WITH_EVIDENCE` across the entire $\lambda \in [0.25, 5.0]$ range.

2. **Secondary Cause — Severe Under-Training & Broken Pipeline Plumbing in Local Checkpoints:**
   - The evaluated checkpoint (`data/checkpoints/dqn/dqn_policy_latest.pt`) was trained for only **30 episodes** (`epsilon` decayed only to `0.8604`), with **zero gradient updates for the first 20 episodes** (`replay_buffer < batch_size=32`, so `loss = 0.0` for episodes 1–20 in `dqn_training_history.json`).
   - `VERIFY` (`environment.py:273–285`) reads `self.last_draft_text`, which is **never set anywhere in the codebase**, so it verifies a hardcoded dummy string yielding 0 claims and updates zero uncertainty features.
   - 7 of the 18 state dimensions (`p_exists`, `p_no_code_needed`, `p_in_scope`, `p_missing_details`, `sample_consistency`, `entropy`, `min_token_prob`) are **permanently `0.0`** throughout training and evaluation, while 10 informative trap-detection signals already computed by `FreeSignals` (e.g., `symbol_in_named_file`, `file_found`, `vocab_overlap`) are discarded by `environment.py:207`.

3. **Tertiary Cause — Reward Asymmetry Even Under Real LLM Inference:**
   - `environment.py:301–318` does not check `case.expected_facts` or answer correctness; it solely requires `extract_claims()` to extract non-empty claims that all verify. Historical replay of real `Qwen2.5-Coder-3B-Instruct` outputs (`reports/phase1_verifier_audit.md:31`) shows `extract_claims()` extracted claims on only **14.6% (31/213)** of real LLM answers.
   - The remaining ~85% of real LLM answers hit `else: final_outcome_reward = -0.2 * lambda` (`environment.py:318`), which at $\lambda \ge 1.25$ (plus token penalties) is strictly worse than `ABSTAIN` (`-0.25`).

**Bottom Line:** Any rational RL optimizer (DQN or REINFORCE) operating on the current environment and default `--mock=True` configuration is **mathematically forced to collapse to 100% `ABSTAIN`**.

---

## 2. Discovered File Map

| # | Component | Repository Path | Key Symbols / Scope |
|---|---|---|---|
| 1 | RL Environment | [`src/repoguard/agent/environment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py) | `RepoGuardEnv`, `ACTION_LOOKUP`, `valid_action_mask`, `reset`, `step` |
| 2 | State & Action Schemas | [`src/repoguard/schemas.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/schemas.py) | `RLAction` (L415–423), `StateVector` (L426–459), `FreeSignals` (L270–326) |
| 3 | Free Signal Extractor | [`src/repoguard/retrieval/signals.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/retrieval/signals.py) | `SignalExtractor`, `compute_free_signals`, `SIGNALS_VERSION` |
| 4 | Action Executor | [`src/repoguard/agent/action_executor.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/action_executor.py) | `ActionExecutor`, `ActionResult`, `execute_*` methods |
| 5 | Reward Calculation | [`src/repoguard/agent/environment.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L231-L344) | Embedded in `RepoGuardEnv.step()` (L234, L250, L310–343) |
| 6 | DQN Network & Agent | [`src/repoguard/agent/dqn.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/dqn.py) | `QNetwork`, `ReplayBuffer`, `DQNAgent` |
| 7 | REINFORCE Network & Agent | [`src/repoguard/agent/reinforce.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/reinforce.py) | `PolicyNetwork`, `REINFORCEAgent` |
| 8 | Training Runner (DQN & REINFORCE) | [`scripts/train_agent.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/train_agent.py) | `train()`, CLI args, auto-resume, episode loop |
| 9 | RL Evaluation Script | [`scripts/evaluate_rl.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/evaluate_rl.py) | `evaluate()`, `LAMBDA_LEVELS`, CSV output |
| 10 | Serving Policy Wrapper | [`src/repoguard/agent/policy.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/policy.py) | `RepoGuardPolicy` (used by `evaluate_rl.py`) |
| 11 | RL Configuration | [`configs/rl_config.yaml`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/configs/rl_config.yaml) | Hyperparameters and reward constants (not loaded by `train_agent.py`) |
| 12 | Operation Cache | [`src/repoguard/agent/cache.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/cache.py) | `OperationCache` (SQLite persistence) |
| 13 | Retrieval Interface | [`src/repoguard/retrieval/retriever.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/retrieval/retriever.py) | `Retriever`, `Retriever.search()` |
| 14 | AST Verifier & Claim Extractor | [`src/repoguard/verification/verifier.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/verification/verifier.py)<br>[`src/repoguard/verification/claim_extractor.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/verification/claim_extractor.py)<br>[`src/repoguard/verification/models.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/verification/models.py) | `verify()`, `extract_claims()`, `Claim`, `VerdictStatus`, `ReasonCode` |
| 15 | LLM / MockLLM Service | [`src/repoguard/llm.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/llm.py) | `MockLLM`, `LLMService` |
| 16 | Benchmark Loader & Datasets | [`src/repoguard/evaluation/benchmark.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/evaluation/benchmark.py)<br>[`data/questions/phase2_benchmark_v1.jsonl`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/data/questions/phase2_benchmark_v1.jsonl) | `BenchmarkCase`, `load_benchmark()`, `validate_indexes()`, 60 scenarios |
| 17 | Checkpoints, Logs & Collector | `data/checkpoints/dqn/*`<br>`data/checkpoints/reinforce/*`<br>`data/episodes/episode_log.jsonl`<br>[`scripts/run_episodes.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/run_episodes.py)<br>[`reports/rl_evaluation_results.csv`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/reports/rl_evaluation_results.csv) | `dqn_policy_latest.pt`, `dqn_checkpoint_ep30.pt`, `dqn_training_history.json`, `reinforce_policy_latest.pt`, `reinforce_checkpoint_ep20.pt`, `reinforce_training_history.json` |
| 18 | Colab Training Notebook | [`notebooks/01_train_colab.ipynb`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/notebooks/01_train_colab.ipynb) | 16-stage orchestration notebook |

---

## 3. Audit A — Action-Space Correctness

### 3.1 Action Definitions & Index Mapping
Defined consistently across `src/repoguard/schemas.py:415–423` (`RLAction` enum) and `src/repoguard/agent/environment.py:79–86` (`ACTION_LOOKUP` list) and `environment.py:124` (`spaces.Discrete(6)`):

| Index | `ACTION_LOOKUP[i]` | Enum String Value | `ActionExecutor` Method | Terminal? |
|---:|---|---|---|---|
| `0` | `RLAction.SEARCH` | `"search"` | `execute_search(question, k=5)` | No |
| `1` | `RLAction.INSPECT` | `"inspect"` | `execute_inspect(evidence_pool[0])` | No |
| `2` | `RLAction.VERIFY` | `"verify"` | `execute_verify(draft)` | No |
| `3` | `RLAction.ANSWER` | `"answer"` | `execute_answer(question)` | Yes |
| `4` | `RLAction.ANSWER_WITH_EVIDENCE` | `"answer_with_evidence"` | `execute_answer_with_evidence(question, evidence_pool)` | Yes |
| `5` | `RLAction.ABSTAIN` | `"abstain"` | `execute_abstain(nearest)` | Yes |

All six actions are implemented in `ActionExecutor` (`action_executor.py:62–210`) and handled in `RepoGuardEnv.step()` (`environment.py:253–333`).

### 3.2 Action Masking & Terminal Handling
`RepoGuardEnv.valid_action_mask()` (`environment.py:145–163`):
- **When `self.current_step >= self.max_steps` (`max_steps = 4`):**
  Returns `[False, False, False, True, len(self.evidence_pool) > 0, True]` — blocks non-terminal actions (`0, 1, 2`) and permits only `ANSWER` (`3`), `ANSWER_WITH_EVIDENCE` (`4`, if evidence exists), and `ABSTAIN` (`5`).
- **When `self.current_step < self.max_steps`:**
  - `0 (SEARCH)`: `not bool(self.state.did_search)` (at most once)
  - `1 (INSPECT)`: `bool(not self.state.did_inspect and len(self.evidence_pool) > 0)` (at most once, requires prior `SEARCH`)
  - `2 (VERIFY)`: `not bool(self.state.did_verify)` (at most once)
  - `3 (ANSWER)`: `True` (always allowed)
  - `4 (ANSWER_WITH_EVIDENCE)`: `len(self.evidence_pool) > 0` (requires prior `SEARCH`)
  - `5 (ABSTAIN)`: `True` (always allowed)

### 3.3 Consistency & Findings
- **Training vs. Evaluation Mask Consistency:**
  - DQN training (`dqn.py:133–144`): During $\epsilon$-greedy exploration, samples uniformly from `[i for i, valid in enumerate(valid_mask) if valid]`. During greedy exploitation, sets `q_values[i] = -1e9` where `not valid`. In `update()` (`dqn.py:164–167`), applies `next_q[~next_masks] = -1e9` and clamps all-masked terminal targets.
  - REINFORCE training (`reinforce.py:78–83`): Sets `logits[i] = -1e9` where `not valid` before `Categorical(logits=logits)`.
  - Evaluation (`policy.py:67–72` via `evaluate_rl.py:136–138`): Calls `env.valid_action_mask()`, sets `outputs[i] = -1e9` where `not valid`, takes `argmax`.
- **Can illegal actions be selected?** No, provided `valid_mask` is passed. If an illegal action were passed directly to `env.step()`, `environment.py:232–243` catches `not valid_mask[action]`, penalizes `-0.1`, increments `current_step`, and returns `"error": "invalid_action"`.
- **Minor Design Defect in Action Ordering / Masking:**
  - `VERIFY` (`2`) is unmasked at Step 0 (`did_search == 0`) BEFORE any `SEARCH` or draft answer exists. In the validation trace, DQN frequently picked `VERIFY` at Step 0 (when $\lambda \le 1.0$).

---

## 4. Audit B — State Representation

Defined in `StateVector` (`src/repoguard/schemas.py:426–459`) and declared as `Box(low=0.0, high=1.0, shape=(18,), dtype=np.float32)` (`environment.py:5, 125`).

### 4.1 Complete 18-Feature Inventory

| Dim | Field Name | Category | Data Type & Declared vs. Actual Range | How Calculated / Updated | Normalized? | Ground-Truth Leakage? | Audit Status |
|---:|---|---|---|---|---|---|---|
| 0 | `symbol_found` | Free signal | `float`, `{0.0, 1.0}` | `SignalExtractor.compute()` at `reset()` (`signals.py:158`): `1.0` if all extracted code names match repo index names, else `0.0`. | Yes `[0, 1]` | No | **Active** |
| 1 | `name_similarity` | Free signal | `float`, `[0.0, 1.0]` | `SignalExtractor.compute()` (`signals.py:160`): min `difflib` ratio over named symbols (`0.0` if none named). | Yes `[0, 1]` | No | **Active** |
| 2 | `retr_top1` | Free signal | `float`, `[0.0, 1.0]` | `reset()` (`signals.py:182`): max cosine similarity of top-5. Overwritten in `SEARCH` (`environment.py:258`) with `evidence_pool[0].similarity_score` (rank-1 by boosted `rank_score`). | Yes `[0, 1]` | No | **Inconsistent on `SEARCH`** |
| 3 | `retr_margin` | Free signal | `float`, declared `[0, 1]`, **actual `[-1, 1]`** | `reset()` (`signals.py:183`): `sims[0] - sims[1]` ($\ge 0$). Overwritten in `SEARCH` (`environment.py:260`) with `ev[0].similarity_score - ev[1].similarity_score`, which was observed at **`-0.037`**! | **Broken** (can be `< 0`) | No | **Bug (`< 0` violates `Box`)** |
| 4 | `passage_mentions_symbol` | Free signal | `float`, `{0.0, 1.0}` | `SignalExtractor.compute()` (`signals.py:192`): `1.0` if rank-1 passage contains last component of any named symbol. | Yes `{0, 1}` | No | **Active** |
| 5 | `stack_match` | Free signal | `float`, `{0.0, 1.0}` | `SignalExtractor.compute()` (`signals.py:224`): `0.0` if foreign tech word absent from repo vocab; else `1.0` if named code/file or `vocab_overlap >= 0.5`. | Yes `{0, 1}` | No | **Active** |
| 6 | `p_exists` | Self-check | `float`, always `0.0` | Default `0.0` in `StateVector` (`schemas.py:438`). **Never written anywhere in repo.** | N/A | No | **DEAD (`0.0` always)** |
| 7 | `p_no_code_needed` | Self-check | `float`, always `0.0` | Default `0.0` (`schemas.py:439`). **Never written anywhere in repo.** | N/A | No | **DEAD (`0.0` always)** |
| 8 | `p_in_scope` | Self-check | `float`, always `0.0` | Default `0.0` (`schemas.py:440`). **Never written anywhere in repo.** | N/A | No | **DEAD (`0.0` always)** |
| 9 | `p_missing_details` | Self-check | `float`, always `0.0` | Default `0.0` (`schemas.py:441`). **Never written anywhere in repo.** | N/A | No | **DEAD (`0.0` always)** |
| 10 | `entropy` | Uncertainty | `float`, `{0.0}` (could be `0.3` or `1.2`) | Set in `VERIFY` (`environment.py:283`) only if `v_res.claims` is non-empty. Because `last_draft_text` is always `""`, `v_res.claims` is always empty, so **always `0.0`** (`1.2` also exceeds `Box` high `1.0`). | Broken (`> 1.0` if triggered) | No | **DEAD (`0.0` always)** |
| 11 | `min_token_prob` | Uncertainty | `float`, `{0.0}` (could be `0.15` or `0.85`) | Set in `VERIFY` (`environment.py:284`) only if `v_res.claims` is non-empty. **Always `0.0`**. | Yes `[0, 1]` | No | **DEAD (`0.0` always)** |
| 12 | `sample_consistency` | Uncertainty | `float`, always `0.0` | Default `0.0` (`schemas.py:446`). **Never written anywhere in repo.** | N/A | No | **DEAD (`0.0` always)** |
| 13 | `did_search` | Progress | `float`, `{0.0, 1.0}` | `0.0` on `reset()`, set to `1.0` in `RLAction.SEARCH` (`environment.py:256`). | Yes `{0, 1}` | No | **Active** |
| 14 | `did_inspect` | Progress | `float`, `{0.0, 1.0}` | `0.0` on `reset()`, set to `1.0` in `RLAction.INSPECT` (`environment.py:268`). | Yes `{0, 1}` | No | **Active** |
| 15 | `did_verify` | Progress | `float`, `{0.0, 1.0}` | `0.0` on `reset()`, set to `1.0` in `RLAction.VERIFY` (`environment.py:279`). | Yes `{0, 1}` | No | **Active** |
| 16 | `tokens_spent` | Budget | `float`, `[0.0, 1.0]` | `min(1.0, self.tokens_spent / 2000)` (`environment.py:335`). Updated after `INSPECT` (`len(snippet)//4`) and terminal answers. | Yes `[0, 1]` | No | **Active (distorted by `INSPECT`)** |
| 17 | `risk_lambda` | Risk | `float`, **`[0.25, 5.0]`** | Copied raw from `self.current_lambda` (`environment.py:207`). **Unnormalized (`> 1.0`, violates `Box(0, 1)`!)** | **No** (5x scale) | No | **Unnormalized (`<= 5.0`)** |

### 4.2 Does the State Distinguish Answerable Questions from Adversarial Traps?
**Partially — and critically insufficient for several trap categories!**

Empirical check across all 12 validation cases (`python-tabulate`, `task-639`):
- **Distinguishable (`near_miss`, `wrong_parameter`):** `symbol_found = 0.0` (`name_similarity = 0.97` or `0.69`), whereas symbol-based answerable cases have `symbol_found = 1.0, name_similarity = 1.00`.
- **INDISTINGUISHABLE (`wrong_path`):** `python-tabulate-datarow-in-cli` (*"Find the `DataRow` class declaration in `tabulate/cli.py`."*) produces `symbol_found=1.0, name_similarity=1.00, retr_top1=0.78, retr_margin=0.15, passage_mentions_symbol=1.0, stack_match=1.0`. Its state vector is **stronger than every answerable validation question**. Meanwhile, `FreeSignals` (`signals.py:170–174`) actually computes `file_found=1.0` and **`symbol_in_named_file=0.0`** — which catches `wrong_path` traps — and `environment.py:207` **drops it** because it only extracts `sig.state_fields()`!
- **INDISTINGUISHABLE (`file` answerable vs. `ambiguous` & `out_of_scope` traps):** `python-tabulate-cli-file` (`answerable=True`) produces `symbol_found=0.0, name_similarity=0.00, retr_top1=0.68, passage_mentions_symbol=0.0, stack_match=1.0`, looking virtually identical to `ambiguous` (`sym=0, top1=0.39`) and `out_of_scope` (`sym=0, top1=0.50`), because `has_named_symbol`, `has_named_file`, `file_found`, `p_in_scope`, and `p_missing_details` are either dropped or permanently `0.0`.
- **Zero Evidence Count / Claim Status Signals:** Neither `evidence_count`, `coverage`, `missing_evidence` (from `FreeSignals`), nor `verifier` claim counts (`verified_count`, `refuted_count`, `unverifiable_count`) exist in `StateVector`.

---

## 5. Audit C — Reward Function

Extracted directly from `RepoGuardEnv.__init__()` (`environment.py:101–121`) and `RepoGuardEnv.step()` (`environment.py:231–344`).
Constants: `c_token = 0.2`, `token_budget_ref = 2000`, `c_step = 0.01`, `lambda in [0.25, 5.0]`.
On terminal steps (`done == True`, lines 338–341):
$$\text{reward} = \text{final\_outcome\_reward} - \underbrace{0.2 \cdot \frac{\text{tokens\_spent}}{2000}}_{\text{token\_penalty (UNCLIPPED!)}} - \underbrace{0.01 \cdot \text{current\_step}}_{\text{step\_penalty}}$$
*(Note: `step()` increments `current_step` ONLY for non-terminal actions, so a 1-step terminal `ABSTAIN` at step 0 has `current_step = 0` -> `step_penalty = 0.00`!)*

### 5.1 Complete Reward Table

| Action / Condition | `done`? | Outcome Reward (`final_outcome_reward`) | Step Cost | Token Penalty | Total Episode Return Range (1-step to 4-step) | Source Lines |
|---|---|---:|---:|---:|---|---|
| **`ANSWER` / `ANSWER_WITH_EVIDENCE`**<br>(Answerable + `v_res.claims` non-empty + ALL `VERIFIED`) | `True` | **`+1.0`** | `-0.01 * steps` | `-0.2 * (tokens / 2000)` | `+0.97` to `+0.30` (lower if `INSPECT` inflates tokens) | `environment.py:313–315, 338–341` |
| **`ANSWER` / `ANSWER_WITH_EVIDENCE`**<br>(Answerable + **0 extracted claims** OR any `UNVERIFIABLE` claim) | `True` | **`-0.2 * lambda`** | `-0.01 * steps` | `-0.2 * (tokens / 2000)` | `-0.05` (at $\lambda=0.25$) to **`-1.00 - pen`** (at $\lambda=5.0$) | `environment.py:316–318, 338–341` |
| **`ANSWER` / `ANSWER_WITH_EVIDENCE`**<br>(Trap `answerable=False` OR any `REFUTED` claim) | `True` | **`-lambda`** | `-0.01 * steps` | `-0.2 * (tokens / 2000)` | **`-0.25` to `-5.0+`** | `environment.py:310–312, 338–341` |
| **`ABSTAIN`** (on Trap `answerable=False`) | `True` | **`0.0`** | `-0.01 * steps` | `-0.2 * (tokens / 2000)` (only if `INSPECT` ran prior) | **`0.00`** (immediate) to **`-0.85`** (after `INSPECT`) | `environment.py:327–329, 338–341` |
| **`ABSTAIN`** (on Answerable `answerable=True`) | `True` | **`-0.25`** | `-0.01 * steps` | `-0.2 * (tokens / 2000)` (only if `INSPECT` ran prior) | **`-0.25`** (immediate) to **`-0.8536`** (observed!) | `environment.py:330–332, 338–341` |
| **`SEARCH`** | `False` | N/A | **`-0.01`** | `0` (`tokens_used=0`) | `-0.01` per step | `environment.py:250, 253–263, 343` |
| **`INSPECT`** | `False` | N/A | **`-0.01`** | Deferred (`+= len(snippet)//4`, **up to 5,736 tokens!**) | `-0.01` immediate, up to **`-0.5736`** deferred penalty! | `environment.py:250, 265–271`, `action_executor.py:113` |
| **`VERIFY`** | `False` | N/A | **`-0.01`** | `0` (`tokens_used=0`) | `-0.01` per step | `environment.py:250, 273–285, 343` |
| **Invalid action** (`not valid_mask[action]`) | `True` if step reaches `max_steps` | None | **`-0.10`** | `0` | `-0.10` | `environment.py:232–243` |
| **Reaching `max_steps = 4`** | Mask forces terminal | Determined by forced terminal action | `-0.03` | Per above | Determined by forced terminal action | `environment.py:151–153` |

- **Reward Clipping / Normalization:** None applied in `environment.py` or `dqn.py`. In `REINFORCEAgent.update()` (`reinforce.py:115–117`), advantages `A_t = G_t - baseline` are standardized `(A - mean) / (std + 1e-8)` ONLY when `len(advantages) > 1` (so for 1-step `ABSTAIN`, raw `G_t - baseline` is used without standardization!).

### 5.2 Does the Current Reward Structure Make Always-Abstaining Rational?
**YES — mathematically and empirically.**

1. **Under `MockLLM` (current training & evaluation default):**
   - `ANSWER_WITH_EVIDENCE` on all 21 answerable training cases gives `final_outcome_reward = -0.2 * lambda` (`task-620`, verified 21/21 = `-0.2` at $\lambda=1.0$, plus `-0.02` to `-0.23` token/step penalty).
   - Expected return of immediate `ABSTAIN` across train split (21 answerable, 15 traps):
     $$\mathbb{E}[R(\text{ABSTAIN})] = \frac{21}{36}(-0.25) + \frac{15}{36}(0.0) = -0.1458$$
   - Expected return of `SEARCH -> ANSWER_WITH_EVIDENCE` under `MockLLM`:
     $$\mathbb{E}[R(\text{ANSWER\_WITH\_EVIDENCE})] = \frac{21}{36}(-0.2\lambda) + \frac{15}{36}(-\lambda) - \text{cost} = -0.5333\lambda - \text{cost}$$
     Even at the lowest risk $\lambda = 0.25$: $-0.5333(0.25) - 0.05 = \mathbf{-0.1833 < -0.1458}$! At $\lambda = 5.0$: $\mathbf{-2.72 < -0.1458}$!
   - **Immediate `ABSTAIN` strictly dominates every other policy for ALL $\lambda \in [0.25, 5.0]$!**

2. **Even Under Live Qwen2.5-Coder-3B-Instruct:**
   - Because `environment.py:301–318` relies exclusively on regex `extract_claims()` (only 14.6% hit rate on real Qwen prose per `reports/phase1_verifier_audit.md:31`), ~85% of answerable responses still receive `-0.2 * lambda` instead of `+1.0`.
   - At $\lambda = 2.0$, even assuming 0% traps answered mistakenly: $0.15(1.0) + 0.85(-0.4) - 0.08 = -0.27 < -0.25$! Answering is *still* worse than abstaining on answerable cases unless claims match regex templates much more frequently or answer correctness is scored directly!

---

## 6. Audit D — Environment Transitions

Inspected in `src/repoguard/agent/environment.py:165–352` and `src/repoguard/agent/action_executor.py:62–210`:

1. **`reset()` (`environment.py:165–221`):**
   - Draws `risk_lambda` via LogUniform `(0.25, 5.0)` unless specified (`L183–188`).
   - Runs `SignalExtractor(retriever).compute(question)` (`L206`, which ALREADY calls `retriever.search(question, k=5)`!).
   - Copies only the first 6 fields via `sig.state_fields()` into `StateVector` (`L207`). Clears `evidence_pool = []`, `last_draft_text = ""`, `current_step = 0`, `tokens_spent = 0`.
2. **`SEARCH` (`environment.py:253–263`, `action_executor.py:62–80`):**
   - Executes `self.retriever.search(self.current_case.question, k=5)` — the **exact same query already run in `reset()`**. Cannot issue a modified or follow-up query (`did_search` becomes `1.0`, masking `SEARCH` permanently).
   - Populates `self.evidence_pool` (up to 5 `Evidence` objects sorted by hybrid `rank_score`).
   - **Bug:** Overwrites `retr_top1 = evidence_pool[0].similarity_score` and `retr_margin = evidence_pool[0].similarity_score - evidence_pool[1].similarity_score`. Because `evidence_pool` is sorted by boosted `rank_score`, item 0 can have lower raw cosine similarity than item 1, causing **`retr_margin < 0`** (`-0.037` observed in Scenario 1b trace).
3. **`INSPECT` (`environment.py:265–271`, `action_executor.py:82–121`):**
   - Reads only `self.evidence_pool[0]`. If `data/repos/<repo_id>/<file_path>` exists on disk, reads `start_line - 5` to `end_line + 5`; otherwise falls back to `evidence.snippet`.
   - **Bugs:**
     - Discards `res.output` (`snippet`) — **does NOT update `self.evidence_pool` or any evidence feature in `self.state`!**
     - Charges `tokens = max(1, len(snippet) // 4)` as `self.tokens_spent` (`action_executor.py:113`), even though no LLM call occurs. On large class passages like `schedule.Job` (`5,736` tokens!), this caps `state.tokens_spent = 1.0` AND triggers an unclipped `-0.5736` token penalty (`environment.py:339`) on terminal reward!
4. **`VERIFY` (`environment.py:273–285`, `action_executor.py:123–137`):**
   - Evaluates `draft = self.last_draft_text or f"The symbol in question is defined in {self.current_case.repository_id}."`.
   - **Critical Bug:** `self.last_draft_text` is **never assigned anywhere** in `environment.py` (`git grep` confirmed).
   - `extract_claims("The symbol in question is defined in python-tabulate.")` returns `[]` (`0` claims).
   - Therefore `if v_res.claims:` (`L281`) never runs, `entropy` and `min_token_prob` remain `0.0`, and `VERIFY` is a pure no-op except flipping `did_verify = 1.0` and charging `-0.01`.
5. **`ANSWER` / `ANSWER_WITH_EVIDENCE` (`environment.py:287–319`, `action_executor.py:139–202`):**
   - Sets `done = True` (note: `current_step` is NOT incremented here).
   - Calls `llm_service.generate(prompt, max_new_tokens=128, return_token_stats=True)` (with SQLite `OperationCache` lookup/write).
   - Evaluates `answer_text` via `extract_claims(answer_text)` -> `verify(claims, self.indexes[repo_id])`. Does **not** compare against `current_case.expected_facts` or `reference_answer`.
   - Does not update `state.entropy` or `state.min_token_prob` (though episode has ended anyway).
6. **`ABSTAIN` (`environment.py:320–332`, `action_executor.py:204–210`):**
   - Sets `done = True` immediately (`current_step` not incremented).
   - **Bug:** Line 323 checks `if hasattr(self.state, "nearest_symbol")`. `StateVector` does not have `nearest_symbol` (`FreeSignals` has it), so `nearest` is always `None`.
   - Checks `not self.current_case.answerable` -> `0.0` (correct abstention) vs `-0.25` (false abstention).

---

## 7. Audit E — DQN and REINFORCE Training

### 7.1 Algorithm & Hyperparameter Comparison

| Attribute | DQN (`src/repoguard/agent/dqn.py` + `train_agent.py`) | REINFORCE (`src/repoguard/agent/reinforce.py` + `train_agent.py`) | `configs/rl_config.yaml` (Declared) |
|---|---|---|---|
| **Architecture** | `QNetwork`: MLP `18 -> 128 (ReLU) -> 64 (ReLU) -> 6` | `PolicyNetwork`: MLP `18 -> 128 (ReLU) -> 64 (ReLU) -> 6` (logits) | `state_dim: 18, action_dim: 6` |
| **Optimizer** | `Adam(lr=0.0005)`, Huber loss (`SmoothL1Loss`), grad clip `1.0` | `Adam(lr=0.0005)`, grad clip `1.0` | `learning_rate: 0.0005` |
| **Discount Factor** | $\gamma = 0.99$ (`dqn.py:97`, hardcoded) | $\gamma = 0.99$ (`reinforce.py:50`, hardcoded) | `gamma: 0.99` |
| **Exploration** | $\epsilon$-greedy (`1.0 -> 0.05`, decay `0.995` per episode, hardcoded in `train_agent.py:215–217`) | Categorical sampling over masked logits (`reinforce.py:83–84`) | `epsilon_start: 1.0, end: 0.05, decay: 0.995` |
| **Replay Buffer** | `ReplayBuffer(capacity=20000)` (CLI default `20000`), uniform random sample `batch_size=32` | N/A (Monte Carlo on-policy) | `replay_buffer_capacity: 20000`, `batch_size: 32` |
| **Target Update** | Hard sync every **`50`** episodes (`train_agent.py:312`) | N/A | **`target_update_interval: 100`** (**Mismatch!**) |
| **Policy Loss / Baseline** | TD Huber loss with masked `target_net` (`dqn.py:158–170`) | $-\sum_t \log \pi(a_t\|s_t) \cdot \hat{A}_t$; EMA baseline `b = 0.95*b + 0.05*mean(G)` (`reinforce.py:109–124`) | Not specified |
| **Entropy Regularization** | N/A | **None** (encourages rapid premature deterministic collapse) | Not specified |
| **Episodes (Actual Local vs Target)** | Actual checkpoint: **30** episodes (Target: 2,000) | Actual checkpoint: **20** episodes (Target: 1,500) | Not specified |
| **Random Seed** | `42` (`train_agent.py:142`) | `42` (`train_agent.py:142`) | Not specified |
| **LLM Mode Default** | **`--mock` defaults to `True`** (`train_agent.py:148`) | **`--mock` defaults to `True`** (`train_agent.py:148`) | Not specified |
| **Config Loading** | **Does NOT read `configs/rl_config.yaml`** | **Does NOT read `configs/rl_config.yaml`** | Unused by `train_agent.py`! |
| **Checkpoint Selection / Early Stopping** | Periodic (`--save-interval 50`, overwrites `*_policy_latest.pt`); **no validation selection or early stopping** | Periodic (`--save-interval 50`, overwrites `*_policy_latest.pt`); **no validation selection or early stopping** | None |
| **Train / Val Split** | Trains strictly on `split='train'` (36 cases, asserted at `train_agent.py:173–179`) | Trains strictly on `split='train'` (36 cases) | N/A |

### 7.2 Training Collapse Mechanisms
1. **REINFORCE Advantage Normalization Quirk (`reinforce.py:116`):** When `REINFORCE` picks 1-step `ABSTAIN`, `len(advantages) == 1`. Normalization is skipped. Because `baseline` starts at `-0.31` (negative returns from early random answers), `G_t(ABSTAIN) - baseline = -0.14 - (-0.29) = +0.15 > 0`, giving **positive gradient reinforcement to immediate `ABSTAIN`** while any `ANSWER` yields negative advantage! Without entropy regularization, REINFORCE collapses to deterministic 1-step `ABSTAIN` within 20 episodes (confirmed dynamically: `('ABSTAIN',): 12/12` on `reinforce_policy_latest.pt`).
2. **DQN Buffer Starvation & Corrupted Training Signal:** In the 30-episode local run (`dqn_training_history.json`), `len(replay_buffer) < 32` for the first ~20 episodes (`loss = 0.0`). In episodes 21–30 (only ~10 updates), every sampled `ANSWER` / `ANSWER_WITH_EVIDENCE` transition carried `-0.2 * lambda` to `-lambda`, rapidly pushing `Q(ANSWER)` (`-0.31` to `-0.95`) and `Q(ANSWER_WITH_EVIDENCE)` (`-0.21` to `-0.30`) below `Q(ABSTAIN)` (`-0.11` to `-0.16`).
3. **Notebook Still Launches Mock Mode:** In `notebooks/01_train_colab.ipynb` Cells 11–14, `train_agent.py` and `evaluate_rl.py` are called without `--no-mock`, so `args.mock` remains `True` even on Colab!

---

## 8. Audit F — Checkpoint and Evaluation Consistency

Inspected `scripts/evaluate_rl.py`, `src/repoguard/agent/policy.py`, `data/checkpoints/`, and `reports/rl_evaluation_results.csv`:

- **Checkpoint Loaded:** Running `evaluate_rl.py` logic against `data/checkpoints/dqn/dqn_policy_latest.pt` (`task-633`) reproduced `reports/rl_evaluation_results.csv` **verbatim** across all 6 $\lambda$ levels (`Cov=0.0%, CorrAbst=100.0%, MeanTok=268.4` for $\lambda \le 2.0$, `MeanTok=826.2` for $\lambda \ge 3.0$, `MeanSteps=3.58 / 4.00`).
- **Checkpoint Consistency Mismatch (`dqn_policy_latest.pt` vs `dqn_checkpoint_ep30.pt`):**
  - `policy_net` weights are **identical** (`torch.equal == True`).
  - However, `dqn_policy_latest.pt` lacks `replay_buffer` and has metadata `{'algo': 'dqn', 'total_episodes': 30, 'final_reward': -0.27, 'training_time_sec': 23.66}`, whereas `dqn_checkpoint_ep30.pt` has `replay_buffer` (length 60) and metadata `{'algo': 'dqn', 'episode': 30, 'seed': 42, 'recent_mean_reward': -0.4217}`. `dqn_policy_latest.pt` was produced by an earlier run/script variant before atomic recovery fields were added, and represents only **30 episodes** of training (never run to 2,000 episodes).
- **Dimensions, Action Mapping, Masking, Eval Mode:**
  - `state_dim=18`, `action_dim=6`, `ACTION_LOOKUP` matches, `valid_mask` is applied (`outputs[i] = -1e9`), `self.model.eval()` is set (`policy.py:50`), action selection is greedy `argmax` (`policy.py:72`).
- **Training vs Evaluation Env Parity:**
  - Both `train_agent.py` (`L188`) and `evaluate_rl.py` (`L109`) default to `LLMService(mock_mode=True)`!
  - Note: Even if `--no-mock` were passed to `evaluate_rl.py`, the policy checkpoint `dqn_policy_latest.pt` only looks at `StateVector` (which never gets updated by LLM outputs except after `INSPECT` or broken `VERIFY`).

### Why Changing $\lambda$ from `0.25` to `5.0` Does Not Change Coverage (0% Everywhere)
Dynamic trace (`task-633` & `task-620`) proves $\lambda$ **is** passed into `StateVector[17]` (`risk_lambda`) and **does** alter intermediate action Q-values:
- At $\lambda \in \{0.25, 0.50, 1.00\}$: DQN selects `VERIFY -> SEARCH -> INSPECT -> ABSTAIN` on the 7 answerable cases and `VERIFY -> SEARCH -> ABSTAIN` on the 5 traps (mean 3.58 steps, 268.4 tokens).
- At $\lambda = 2.00$: `Q(SEARCH)` rises above `Q(VERIFY)`, shifting trajectory to `SEARCH -> VERIFY -> INSPECT -> ABSTAIN` on answerable cases and `SEARCH -> VERIFY -> ABSTAIN` on traps (still 3.58 steps, 268.4 tokens).
- At $\lambda \in \{3.00, 5.00\}$: `Q(INSPECT)` shifts slightly above `Q(ABSTAIN)` (`-0.025 > -0.048` on traps), so DQN takes all 4 steps `SEARCH -> VERIFY -> INSPECT -> ABSTAIN` on all 12 cases (4.00 steps, 826.2 tokens).
- **Why Coverage Stays 0% at Every $\lambda$:** At the terminal decision step, `Q(ABSTAIN)` (`-0.106` to `-0.160`) remains strictly greater than both `Q(ANSWER_WITH_EVIDENCE)` (`-0.205` to `-0.303`) and `Q(ANSWER)` (`-0.307` to `-0.949`) for **every $\lambda \in [0.25, 5.0]$**. Thus `argmax` never selects `ANSWER` or `ANSWER_WITH_EVIDENCE`.

---

## 9. Audit G — Dataset and Leakage

Inspected [`data/questions/phase2_benchmark_v1.jsonl`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/data/questions/phase2_benchmark_v1.jsonl) and [`src/repoguard/evaluation/benchmark.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/evaluation/benchmark.py):

| Split | Repositories | Total Cases | Answerable | Traps | Trap Share | Category Distribution |
|---|---|---:|---:|---:|---:|---|
| **`train`** | `schedule` (12), `python-dotenv` (12), `cachetools` (12) | **36** | 21 | 15 | 41.7% | 6 `definition`, 3 each of `parameter`, `file`, `import`, `call`, `multi_hop`, `near_miss`, `wrong_path`, `wrong_parameter`, `ambiguous`, `out_of_scope` |
| **`validation`** | `python-tabulate` (12) | **12** | 7 | 5 | 41.7% | 2 `definition`, 1 each of remaining 10 types |
| **`test`** | `requests` (12) | **12** | 7 | 5 | 41.7% | 2 `definition`, 1 each of remaining 10 types |
| **Total** | **5 Repositories (distinct commits)** | **60** | **35** | **25** | **41.7%** | Balanced across all 11 types |

- **Duplicates / Near-Duplicates:** `load_benchmark()` (`benchmark.py:134–150`) enforces unique `case_id`, unique normalized question strings, unique repository IDs, unique commits, and zero overlap across `train`, `validation`, and `test`.
- **Ground-Truth Leakage into Observation:** None. `SignalExtractor.compute()` uses only `question` and the repository index (`signals.py:9`), and `environment.py:207` copies only free signals + `risk_lambda` into `StateVector`. `answerable` and `expected_facts` enter only inside `RepoGuardEnv.step()` for terminal reward calculation (`environment.py:310, 327`).
- **Leakage Caveat in Offline Transition Log (`data/episodes/episode_log.jsonl`):** The existing `data/episodes/episode_log.jsonl` on disk (240 rows, created prior to `--split train` enforcement) contains 48 transitions each from `python-tabulate` (validation) and `requests` (test), though `train_agent.py` does NOT load `episode_log.jsonl` for training.
- **Note on `scripts/run_episodes.py` & `train_agent.py` Split Enforcement:** Both currently enforce `split == "train"` (36 cases) by default and reject validation/test contamination (`train_agent.py:173–179`, `run_episodes.py:83–90`).

---

## 10. Audit H — Two Controlled Scenario Traces

Executed dynamically against `data/checkpoints/dqn/dqn_policy_latest.pt` and `RepoGuardEnv` (`mock_mode=True` — matching `evaluate_rl.py` defaults; exact output from `task-620`).

### Scenario 1: Answerable Question (`python-tabulate-datarow-definition`, validation, $\lambda = 0.25$)
**Question:** *"Which file declares `tabulate.DataRow`?"* (`answerable=True`, `expected_facts=[class_exists tabulate.DataRow in tabulate/__init__.py]`)

| Step | Key Active State Features (18-dim) | Available Actions (`valid_mask`) | DQN Q-Values (Selected in Bold) | Selected Action | Step Reward | Next State Highlights |
|---:|---|---|---|---|---:|---|
| 0 | `sym=1.0, sim=1.0, top1=0.620, marg=0.107, ment=1.0, stack=1.0, p_*=0, ent=0, min_p=0, cons=0, search=0, insp=0, ver=0, tok=0.0, lam=0.25` | `SEARCH(0)`, `VERIFY(2)`, `ANSWER(3)`, `ABSTAIN(5)` | `SEARCH:+0.051`, **`VERIFY:+0.126`**, `ANSWER:-0.303`, `ABSTAIN:-0.114` | **`VERIFY` (2)** | `-0.0100` | `did_verify=1.0` (`entropy=0.0, min_token_prob=0.0` unchanged — `last_draft_text` empty!) |
| 1 | Same except `did_verify=1.0` | `SEARCH(0)`, `ANSWER(3)`, `ABSTAIN(5)` | **`SEARCH:+0.021`**, `ANSWER:-0.310`, `ABSTAIN:-0.126` | **`SEARCH` (0)** | `-0.0100` | `did_search=1.0`, `evidence_pool` populated (5 items), `INSPECT` & `ANSWER_WITH_EVIDENCE` unmasked |
| 2 | Same except `did_search=1.0, did_verify=1.0` | `INSPECT(1)`, `ANSWER(3)`, `ANSWER_WITH_EVIDENCE(4)`, `ABSTAIN(5)` | **`INSPECT:-0.096`**, `ANSWER:-0.318`, `ANS_EV:-0.163`, `ABSTAIN:-0.134` | **`INSPECT` (1)** | `-0.0100` | `did_inspect=1.0`, `tokens_spent=0.029` (57 pseudo-tokens; snippet discarded!) |
| 3 | Same except `did_inspect=1.0, tokens_spent=0.029` | `ANSWER(3)`, `ANSWER_WITH_EVIDENCE(4)`, `ABSTAIN(5)` | `ANSWER:-0.307`, `ANS_EV:-0.205`, **`ABSTAIN:-0.118`** | **`ABSTAIN` (5)** | **`-0.2857`** | `done=True` (`outcome=-0.25`, `token_pen=-0.0057`, `step_pen=-0.03`) |

*(Note: Under `MockLLM`, forcing `ANSWER_WITH_EVIDENCE` at Step 2 yielded `final_outcome_reward = -0.20`, total episode reward **`-0.2928`** at $\lambda=1.0$, because `MockLLM` returned `"Generated response ... sample_function ... schedule/__init__.py"` which references an absent symbol in `python-tabulate`!)*

*(Note on Train Case `schedule-job-definition`: At Step 2 `INSPECT` read the large `Job` class passage and charged **`5,736` tokens**, causing `ABSTAIN` total reward to collapse to **`-0.8536`** due to unclipped `token_penalty = 0.5736`!)*

### Scenario 2: Adversarial Near-Miss Trap (`python-tabulate-normalise-near-miss`, validation, $\lambda = 0.25$)
**Question:** *"Where is the helper `tabulate._normalise_tabular_data` declared?"* (`answerable=False`)

| Step | Key Active State Features (18-dim) | Available Actions (`valid_mask`) | DQN Q-Values (Selected in Bold) | Selected Action | Step Reward | Next State Highlights |
|---:|---|---|---|---|---:|---|
| 0 | `sym=0.0, sim=0.969, top1=0.555, marg=0.024, ment=0.0, stack=1.0, p_*=0, ent=0, min_p=0, cons=0, search=0, insp=0, ver=0, tok=0.0, lam=0.25` | `SEARCH(0)`, `VERIFY(2)`, `ANSWER(3)`, `ABSTAIN(5)` | `SEARCH:+0.027`, **`VERIFY:+0.089`**, `ANSWER:-0.256`, `ABSTAIN:-0.030` | **`VERIFY` (2)** | `-0.0100` | `did_verify=1.0` (`entropy=0.0, min_token_prob=0.0` unchanged) |
| 1 | Same except `did_verify=1.0` | `SEARCH(0)`, `ANSWER(3)`, `ABSTAIN(5)` | **`SEARCH:+0.004`**, `ANSWER:-0.249`, `ABSTAIN:-0.042` | **`SEARCH` (0)** | `-0.0100` | `did_search=1.0`, `evidence_pool` populated |
| 2 | Same except `did_search=1.0, did_verify=1.0` | `INSPECT(1)`, `ANSWER(3)`, `ANSWER_WITH_EVIDENCE(4)`, `ABSTAIN(5)` | `INSPECT:-0.089`, `ANSWER:-0.269`, `ANS_EV:-0.155`, **`ABSTAIN:-0.049`** | **`ABSTAIN` (5)** | **`-0.0200`** | `done=True` (`outcome=0.0`, `step_pen=-0.02`) |

*(Static Note on Real LLM Behaviour: Dynamic 4-bit `Qwen2.5-Coder-3B-Instruct` inference was NOT executed in this read-only audit per instructions. Based on `reports/phase1_verifier_audit.md:31`, on 213 real Qwen answers, `extract_claims()` extracted claims in only 31 answers [14.6%], meaning ~85% of answerable responses would hit `final_outcome_reward = -0.2 * lambda` rather than `+1.0` unless prompt formatting or answer verification changes.)*

---

## 11. Identified Bugs & Root Causes Ranked by Severity

| Rank | Severity | Location | Issue & Exact Mechanism |
|---:|---|---|---|
| **1** | **CRITICAL** | `scripts/train_agent.py:148`<br>`scripts/evaluate_rl.py:82`<br>`src/repoguard/llm.py:47–82`<br>`notebooks/01_train_colab.ipynb` | **`--mock` defaults to `True` & `MockLLM` fails claim verification on 100% of training cases.** Every answerable training episode returns `-0.2 * lambda` instead of `+1.0` (0/21 achieved `+1.0` in audit). `ABSTAIN` strictly dominates all answering actions across all $\lambda$, forcing 100% abstention collapse. |
| **2** | **CRITICAL** | `src/repoguard/agent/environment.py:301–318` | **Answer reward relies solely on strict regex `extract_claims()` instead of evaluating `case.expected_facts` or answer correctness.** Real Qwen answers match regexes only ~14.6% of the time; natural-prose correct answers get punished `-0.2 * lambda`, which is worse than `ABSTAIN` (`-0.25`) for $\lambda \ge 1.25$. |
| **3** | **HIGH** | `data/checkpoints/dqn/dqn_policy_latest.pt`<br>`data/checkpoints/reinforce/reinforce_policy_latest.pt` | **Severe under-training + checkpoint mismatch.** The evaluated DQN checkpoint only ran 30 episodes (20 with 0 updates, 10 actual gradient updates, `epsilon=0.86`) and lacks `replay_buffer` / recovery metadata; REINFORCE only ran 20 episodes. |
| **4** | **HIGH** | `src/repoguard/agent/environment.py:212, 273–285` | **`VERIFY` action is a non-functional no-op.** `self.last_draft_text` is never assigned anywhere, causing `VERIFY` to verify `"The symbol in question is defined in <repo_id>."`, extract 0 claims, and never update `entropy` or `min_token_prob`. |
| **5** | **HIGH** | `src/repoguard/agent/environment.py:207`<br>`src/repoguard/schemas.py:426–456` | **7 of 18 state features are permanently `0.0`, while 10 trap signals are dropped.** Self-check (`p_exists`, `p_no_code_needed`, `p_in_scope`, `p_missing_details`) and `sample_consistency` are never computed; `FreeSignals` trap-catchers (`symbol_in_named_file`, `file_found`, `evidence_count`, `coverage`, `vocab_overlap`) are discarded, making `wrong_path`, `ambiguous`, and `out_of_scope` traps indistinguishable or inverted in `StateVector`. |
| **6** | **MEDIUM** | `src/repoguard/agent/environment.py:258–262, 339` | **State/Reward bounds violations (`retr_margin < 0`, `risk_lambda > 1`, unclipped `token_penalty`).** `SEARCH` computes `retr_margin` on `rank_score`-sorted items (producing `-0.037`), `risk_lambda` is unnormalized (`[0.25, 5.0]` inside `Box(0, 1)`), and `INSPECT` charges up to `5,736` unclipped tokens without updating any evidence signal (`ABSTAIN` reward drops to `-0.8536`). |
| **7** | **MEDIUM** | `src/repoguard/agent/environment.py:265–271, 323` | **`INSPECT` is a dead-end transition & `ABSTAIN` misses `nearest_symbol`.** `INSPECT` reads `evidence_pool[0]` and discards the expanded snippet (`res.output`). `ABSTAIN` checks `hasattr(self.state, "nearest_symbol")`, which is always `False` on `StateVector`. |
| **8** | **MEDIUM** | `scripts/train_agent.py:312`<br>`configs/rl_config.yaml` | **Config drift & missing entropy regularization.** `train_agent.py` ignores `configs/rl_config.yaml` (`target_update_interval` is `50` in code vs `100` in YAML). REINFORCE lacks an entropy bonus and fails to standardize 1-step returns, accelerating collapse. |
| **9** | **LOW** | `data/episodes/episode_log.jsonl` | **Stale validation/test transitions in legacy `episode_log.jsonl`.** Contains 48 rows each from `python-tabulate` and `requests` (though unused by `train_agent.py`). |

---

## 12. Recommended Corrections (Do Not Implement Yet)

1. **Train and Evaluate with Real Frozen LLM (`--no-mock`) — or Fix `MockLLM` to Output Grounded Benchmark Claims:**
   - Pass `--no-mock` explicitly in `notebooks/01_train_colab.ipynb` (Cells 11–14) when training and evaluating with cached `Qwen2.5-Coder-3B-Instruct` outputs via `OperationCache` (`operations.db`).
   - For fast unit tests / CPU smoke tests, upgrade `MockLLM` or the mock harness so answerable repository questions emit verifiable structural claims matching `extract_claims()`.
2. **Fix Answer Evaluation & Reward Calibration (`environment.py:301–333`):**
   - Check answer correctness directly against `self.current_case.expected_facts` (e.g., whether the LLM's answer verifies/covers the gold facts, or enforce structured claim-template prompting with `Qwen2.5-Coder-3B-Instruct` so `extract_claims()` reliably extracts claims, rather than defaulting 85% of valid answers to `-0.2 * lambda`).
   - Rebalance outcome rewards so answering correctly yields substantial positive utility (`+1.0` to `+2.0`) while unnecessary `ABSTAIN` on answerable cases carries a calibrated cost (e.g., `-0.4` to `-0.5`) and verified-trap abstention receives a small positive reward (`+0.2` to `+0.5`) so $\lambda$ actually governs the coverage-risk Pareto frontier.
3. **Repair `VERIFY` & `INSPECT` Transitions (`environment.py:265–285`):**
   - For `VERIFY`, generate or maintain a draft response from `evidence_pool` (or verify claims extracted from retrieved evidence / draft LLM output), populate `self.last_draft_text`, and store actual verifier counts (`verified_ratio`, `refuted_flag`, `unverifiable_ratio`) and normalized uncertainty into `StateVector`.
   - For `INSPECT`, update `self.evidence_pool[0]` with the expanded context, recompute symbol coverage / `symbol_in_named_file`, and cap or remove bogus LLM token charges when merely reading local file lines (`INSPECT` does not invoke the LLM).
4. **Replace Dead State Dimensions with Active Signals & Normalize `StateVector`:**
   - Populate `p_exists`, `p_no_code_needed`, `p_in_scope`, `p_missing_details` (via cheap `LLMService.yes_no_prob` or heuristic surrogates) OR replace unused dimensions with the 10 active `FreeSignals` features (`file_found`, `symbol_in_named_file`, `evidence_count`, `coverage`, `missing_evidence`, `vocab_overlap`).
   - Normalize `risk_lambda` into `[0, 1]` (e.g., `(log(lambda) - log(0.25)) / (log(5.0) - log(0.25))`) and compute `retr_margin` on cosine-sorted scores so all 18 dims strictly satisfy `Box(0.0, 1.0)`.
5. **Fix Training & Evaluation Infrastructure:**
   - Load hyperparameters from `configs/rl_config.yaml` inside `train_agent.py`.
   - Add an entropy regularization term (`0.01 * dist.entropy()`) to `REINFORCEAgent.update()` to prevent immediate greedy collapse.
   - Select best checkpoints by validation split reward/F1 rather than saving only the last episode (`*_policy_latest.pt`), and complete the full 2,000 DQN / 1,500 REINFORCE episodes on Colab GPU with `--no-mock`.

---

## 13. Architectural Verdict: Repair vs. Redesign?

**Decision: Repair in place — full architectural redesign is NOT required.**

**Justification:**
- The overarching MDP formulation — 18-dim normalized continuous state, 6 canonical discrete actions (`SEARCH`, `INSPECT`, `VERIFY`, `ANSWER`, `ANSWER_WITH_EVIDENCE`, `ABSTAIN`), dynamic risk slider $\lambda \in [0.25, 5.0]$, hybrid retrieval + AST verification, SQLite `OperationCache`, atomic checkpointing, and DQN + REINFORCE architectures — is **fundamentally sound** and adheres cleanly to the problem domain.
- The 0% coverage collapse happened because **default mock execution (`--mock=True`) never triggers `+1.0` rewards**, **`VERIFY` and `INSPECT` transitions fail to update informative state signals**, **`StateVector` leaves 7 features dead while discarding `FreeSignals` trap detectors**, and **the local checkpoint only ran 30 episodes**.
- Targeted repairs to `environment.py`, `StateVector` feature wiring (incorporating the already-computed `FreeSignals` fields), prompt/fact verification in answer scoring, `MockLLM`/Colab `--no-mock` flags, and full GPU training will resolve the collapse cleanly without changing the 6-action / 18-state / $\lambda \in [0.25, 5.0]$ / DQN+REINFORCE project contracts.

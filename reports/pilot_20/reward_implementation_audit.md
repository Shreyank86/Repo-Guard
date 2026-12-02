# RepoGuard — Phase 3A: Reward Implementation Audit (READ-ONLY)

**Date:** December 2, 2026  
**Scope:** Strict read-only audit of the current RL reward implementation after Phase 1 (claim extractor remediation) and Phase 2 (`GenerationOutcome` classification), prior to Phase 3 (reward remediation).  
**Status:** Verified against repository source code, configs, and unit tests. Zero source, test, config, prompt, dataset, or checkpoint files were modified.

---

## 1. Executive Summary

1. **Verified Current Behaviour:** RepoGuard's RL reward is computed in `RepoGuardEnv.step()` ([`environment.py:427-585`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L427-L585)) and `RepoGuardEnv._compute_answer_outcome()` ([`environment.py:379-425`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L379-L425)). Non-terminal actions (`SEARCH`, `INSPECT`, `VERIFY`) return `-c_step = -0.01`, while terminal actions (`ANSWER`, `ANSWER_WITH_EVIDENCE`, `ABSTAIN`) return `final_outcome_reward - token_penalty` with `step_penalty = 0.0` (avoiding double-counting non-terminal step costs).
2. **Phase 2 Integration Status:** `classify_generation_outcome()` ([`action_executor.py:84-91`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/action_executor.py#L84-L91)) successfully prevents `extract_claims()` from running on `EXPLICIT_LLM_ABSTAIN` and `EMPTY_OR_MALFORMED` in `_compute_answer_outcome()` ([`environment.py:387-393`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L387-L393)). However, because Phase 3 reward remediation has **not** been implemented yet, both `EXPLICIT_LLM_ABSTAIN` and `EMPTY_OR_MALFORMED` still produce an empty `VerificationResult` (`claims=[]`) and fall into the legacy zero-claim reward branches: `-lambda` when `answerable=False`, and `-0.2 * min(lambda, 2.5)` when `answerable=True`.
3. **Zero Ground-Truth Leakage:** `answerable` and `expected_facts` are used exclusively in terminal reward calculation (`_compute_answer_outcome()`, `RLAction.ABSTAIN`), `reset()` `info` metadata (`environment.py:373`), and offline evaluation (`benchmark_scoring.py`). They never enter `StateVector`, `SignalExtractor`, `valid_action_mask()`, retrieval, or generation prompts.
4. **Key Remaining Gaps:**
   - **Critical:** `EXPLICIT_LLM_ABSTAIN` on `answerable=False` still receives `-lambda - token_penalty` (up to `-5.20`), and `EMPTY_OR_MALFORMED` is conflated with `CLAIM_EXTRACTION_FAILURE` and `EXPLICIT_LLM_ABSTAIN`.
   - **High:** `required_facts == 0 and all_verified` awards `+1.0` for any single verified claim regardless of relevance; `configs/rl_config.yaml` keys `r_correct` and `r_abstain` are not wired into `build_env_kwargs()` or `RepoGuardEnv`; `EXPLICIT_LLM_ABSTAIN` on `answerable=True` is penalized differently (`-0.2 * min(lambda, 2.5) - T`, up to `-0.5 - T`) than `RLAction.ABSTAIN` (`-0.25`).
   - **Medium:** `ActionExecutor.execute_verify()` ([`action_executor.py:381-397`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/action_executor.py#L381-L397)) short-circuits empty/whitespace drafts before `classify_generation_outcome()`, omitting `"generation_outcome"` from `metadata`; extra unverifiable claims alongside matched facts downgrade partial credit or trigger `-0.2 * min(lambda, 2.5)`.

---

## 2. Actual Reward Formulas and Coefficients

### Configured vs. Hardcoded Coefficients

From [`configs/rl_config.yaml:15-23`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/configs/rl_config.yaml#L15-L23) and [`config_loader.py:178-197`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/config_loader.py#L178-L197):

| Parameter | `rl_config.yaml` Value | Wired via `build_env_kwargs()`? | `RepoGuardEnv` Source |
|---|---:|:---:|---|
| `c_token` | `0.2` | Yes (`config_loader.py:187`) | `self.c_token` (`environment.py:125, 145`) |
| `token_budget_ref` | `2000` | Yes (`config_loader.py:188`) | `self.token_budget_ref` (`environment.py:126, 146`) |
| `c_step` | `0.01` | Yes (`config_loader.py:189`) | `self.c_step` (`environment.py:127, 147`) |
| `lambda_min` | `0.25` | Yes (`config_loader.py:190`) | `self.lambda_min` (`environment.py:128, 148`) |
| `lambda_max` | `5.0` | Yes (`config_loader.py:191`) | `self.lambda_max` (`environment.py:129, 149`) |
| `max_steps_per_episode` | `4` | Yes (`config_loader.py:192`) | `self.max_steps` (`environment.py:130, 150`) |
| `r_correct` | `1.0` | **No** (ignored by `config_loader.py`) | Hardcoded `1.0` (`environment.py:416`) |
| `r_abstain` | `0.0` | **No** (ignored by `config_loader.py`) | Hardcoded `0.0` (`environment.py:551`) |
| `lambda_default` | `1.0` | **No** | `StateVector` default `1.0` (`schemas.py:453`) |

> [!NOTE]
> Additional outcome coefficients are hardcoded directly in `environment.py` and do not appear in `configs/rl_config.yaml`: partial credit factor `0.5` (`L418`), verified-but-irrelevant penalty `-0.1 * min(lambda, 2.0)` (`L420`), fallback zero/unverifiable-claim penalty `-0.2 * min(lambda, 2.5)` (`L423`), false controller abstention `-0.25` (`L551`), and invalid-action penalty `-0.1` (`L440`).

### Exact Current Reward Formula by Semantic Outcome

The current codebase does **not** implement nine distinct reward branches. Instead, terminal `ANSWER` / `ANSWER_WITH_EVIDENCE` outcomes collapse into five branches inside `_compute_answer_outcome()` (`environment.py:410-423`), `RLAction.ABSTAIN` has a two-branch formula (`environment.py:551`), and `VERIFY` is a non-terminal step (`environment.py:488-515, 574`).

Let $T = c_{\text{token}} \cdot \min\!\left(1.0, \frac{\text{tokens\_spent}}{\text{token\_budget\_ref}}\right)$ (`environment.py:563-565`) and $\lambda = \text{self.current\_lambda} \in [0.25, 5.0]$.

| # | Semantic Outcome | Current Code Branch & Exact Formula | `risk_lambda` Applied? | Token Cost Applied? | Step Cost Applied? | Source Lines | Conditions Changing Reward |
|---|---|---|---|---|---|---|---|
| 1 | **Correct answer** | `final_outcome_reward = 1.0`; total: `1.0 - T` | No | Yes (`-T`) | `0.0` on terminal step (`-0.01` on prior steps) | `env:412-416, 562-569` | Requires `answerable=True`, `not has_refuted`, `all_verified=True`, and (`matched_facts == required_facts` or `required_facts == 0`). |
| 2 | **Partially supported answer** | `final_outcome_reward = round(0.5 * (matched_facts / max(1, required_facts)), 4)`; total: `outcome - T` | No | Yes (`-T`) | `0.0` on terminal step | `env:417-418, 562-569` | Requires `answerable=True`, `not has_refuted`, `matched_facts > 0`, and either `matched_facts < required_facts` or `not all_verified`. |
| 3 | **Unsupported answer** | If `answerable=True` & `claims` non-empty with `UNVERIFIABLE` (no refuted, `matched_facts == 0`): `-0.2 * min(lambda, 2.5) - T`. If `answerable=False`: `-lambda - T`. | Yes (`min(lambda, 2.5)` or full `lambda`) | Yes (`-T`) | `0.0` on terminal step | `env:410-411, 421-423, 562-569` | Note: if `all_verified=True` and `required_facts > 0` and `matched_facts == 0`, uses `-0.1 * min(lambda, 2.0) - T` (`env:419-420`). |
| 4 | **Refuted answer** | `final_outcome_reward = -lambda`; total: `-lambda - T` | Yes (`-lambda`) | Yes (`-T`) | `0.0` on terminal step | `env:410-411, 562-569` | Triggered whenever `has_refuted` is True (even if other claims matched `expected_facts`) OR `not answerable`. |
| 5 | **Explicit LLM abstention** | `gen_outcome == EXPLICIT_LLM_ABSTAIN` skips `extract_claims()`, creating empty `v_res`. Falls into `else`: `-0.2 * min(lambda, 2.5) - T` (`answerable=True`) or `-lambda - T` (`answerable=False`). | Yes (`min(lambda, 2.5)` or `lambda`) | Yes (`-T`) | `0.0` on terminal step | `env:387-393, 410-411, 421-423` | **Not differentiated** from zero-claim answers in reward calculation yet. |
| 6 | **Controller-selected abstention** (`RLAction.ABSTAIN`) | `final_outcome_reward = 0.0` (`answerable=False`) or `-0.25` (`answerable=True`); total: `final_outcome_reward - T` | No | Yes (`-T` if prior `VERIFY` spent tokens; `0.0` otherwise) | `0.0` on terminal step | `env:545-556, 562-569` | Marginal token cost of `ABSTAIN` is `0`, but episode-level `self.tokens_spent` from any prior `VERIFY` step is still penalized via `T`. |
| 7 | **Claim extraction failure** (substantive prose, 0 claims) | `gen_outcome == SUBSTANTIVE_ANSWER`, `extract_claims()` returns `[]`. Falls into `else`: `-0.2 * min(lambda, 2.5) - T` (`answerable=True`) or `-lambda - T` (`answerable=False`). | Yes (`min(lambda, 2.5)` or `lambda`) | Yes (`-T`) | `0.0` on terminal step | `env:389-391, 410-411, 421-423` | Same branch as `EXPLICIT_LLM_ABSTAIN`, `EMPTY_OR_MALFORMED`, and `UNVERIFIABLE` claims. |
| 8 | **Empty or malformed generation** | `gen_outcome == EMPTY_OR_MALFORMED` skips `extract_claims()`, creating empty `v_res`. Falls into `else`: `-0.2 * min(lambda, 2.5) - T` (`answerable=True`) or `-lambda - T` (`answerable=False`). | Yes (`min(lambda, 2.5)` or `lambda`) | Yes (`-T`) | `0.0` on terminal step | `env:387-393, 410-411, 421-423` | Same branch as `EXPLICIT_LLM_ABSTAIN` and `CLAIM_EXTRACTION_FAILURE`. |
| 9 | **Inconclusive verification** (`VERIFY` step) | Non-terminal `step_reward = -c_step = -0.01` | No | No (deferred to terminal step) | Yes (`-c_step = -0.01`) | `env:457, 488-515, 573-574` | `execute_verify()` returns `success=False` only on empty/whitespace draft (`action_executor.py:381-397`), leaving `did_verify=0.0`; `UNVERIFIABLE` claims still set `did_verify=1.0`, `verify_support=0.0`, and return `-0.01`. |

*Special case (Invalid action):* If `!valid_mask[action]`, `step()` immediately returns `step_reward = -0.1` (`environment.py:439-450`), ignoring `c_step` and `token_penalty`, and terminates only if `current_step >= max_steps`.

---

## 3. Reward-Flow Explanation

1. **Action Selection & Masking:** Caller obtains `valid_mask` from `env.reset()` (`environment.py:375`) or `env.step()` (`environment.py:581`) and passes `action` to `env.step(action)`.
2. **Non-Terminal Execution (`SEARCH`, `INSPECT`, `VERIFY`):**
   - `step_reward` is initialized to `-self.c_step` (`-0.01`, `environment.py:457`).
   - `SEARCH` and `INSPECT` spend `0` LLM tokens (`environment.py:461-486`).
   - `VERIFY` calls `_generate_and_store_draft(draft_mode)` (`environment.py:490`), which invokes `ActionExecutor.execute_answer()` or `execute_answer_with_evidence()` if no cached episode draft exists for `(mode, ctx_hash)`. `draft_tokens` is added to `self.tokens_spent` (`environment.py:492`), and `self.state.tokens_spent` is updated (`environment.py:559`), **but `token_penalty` is not subtracted from the step reward** because `done == False` (`environment.py:573-574`).
3. **Terminal Execution (`ANSWER`, `ANSWER_WITH_EVIDENCE`, `ABSTAIN`):**
   - `done = True` (`environment.py:518, 546`).
   - For `ANSWER*`, `_generate_and_store_draft(mode)` generates or reuses the episode draft (`environment.py:521`), updates `self.tokens_spent`, and passes `answer_text` to `_compute_answer_outcome(answer_text)` (`environment.py:526`).
   - For `ABSTAIN`, `execute_abstain(nearest)` runs with `tokens_used=0` (`environment.py:549`, `action_executor.py:595`), and `final_outcome_reward` is `0.0` (unanswerable) or `-0.25` (answerable) (`environment.py:551`).
   - Terminal reward is computed as `reward = final_outcome_reward - token_penalty - 0.0` (`environment.py:562-569`).
4. **Transition Storage:** `step()` returns `(obs, reward, done, False, info)`, which training loops push directly into `ReplayBuffer.push(state, action, reward, next_state, done, valid_mask)` ([`dqn.py:105-114`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/dqn.py#L105-L114)) without modifying `reward`.

---

## 4. Token and Step Cost Audit

### Token Cost
- **Formula:**
  $$\text{token\_penalty} = c_{\text{token}} \cdot \min\!\left(1.0, \frac{\text{self.tokens\_spent}}{\text{self.token\_budget\_ref}}\right)$$
  implemented at [`environment.py:563-565`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L563-L565).
- **Source of token counts:** `GenerationResult.total_tokens = prompt_tokens + completion_tokens` in [`llm.py:91`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/llm.py#L91) (mock) and [`llm.py:460`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/llm.py#L460) (live), propagated via `ActionResult.tokens_used` ([`action_executor.py:505, 539`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/action_executor.py#L505)).
- **Configured values:** `c_token = 0.2`, `token_budget_ref = 2000` ([`configs/rl_config.yaml:18-19`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/configs/rl_config.yaml#L18-L19)).
- **Explicit LLM abstentions:** Token cost **is** applied, because `ANSWER` / `ANSWER_WITH_EVIDENCE` (or `VERIFY`) ran the LLM to produce the `"ABSTAIN ..."` text, charging `prompt_tokens + completion_tokens`.
- **Controller abstentions (`RLAction.ABSTAIN`):** `execute_abstain()` uses `0` tokens (`action_executor.py:595`). However, `step()` computes `token_penalty` from cumulative `self.tokens_spent` (`environment.py:563-565`), so if `VERIFY` generated a draft earlier in the episode, `ABSTAIN` still pays `token_penalty` for those earlier tokens.
- **Double-charging guard:** `_generate_and_store_draft()` tracks `self._charged_draft_keys: set[tuple[str, str]]` keyed by `(mode, ctx_hash)` (`environment.py:247-285`). Reusing an episode draft (e.g., `VERIFY` followed by `ANSWER_WITH_EVIDENCE` on the same evidence pool) returns `charged_tokens = 0`. No path double-charges the same draft.

### Step Cost
- **Non-terminal step cost:** Applied once per non-terminal step (`SEARCH`, `INSPECT`, `VERIFY`) at `environment.py:457, 574` (`reward = -self.c_step = -0.01`).
- **Terminal step cost:** Explicitly `0.0` (`step_penalty = 0.0` at `environment.py:567`). `cumulative_step_penalty` (`environment.py:568`) is logged in `info` for diagnostics only and is **not** subtracted from `reward`.
- **Double-counting check:** Verified safe — `test_env_single_step_penalty_and_max_steps_enforcement` ([`test_pilot_readiness.py:154-183`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/tests/unit/test_pilot_readiness.py#L154-L183)) explicitly guards against double-counting.

### Concrete Numerical Example (Configured Values)
Suppose an answerable episode runs:
1. Step 1: `SEARCH` -> `reward = -0.01`, `tokens_spent = 0`.
2. Step 2: `VERIFY` (`mode="evidence"`) -> LLM uses `320` prompt + `80` completion = `400` tokens -> `self.tokens_spent = 400`, `reward = -0.01`.
3. Step 3: `ANSWER_WITH_EVIDENCE` (same evidence pool, reuses draft) -> `charged_tokens = 0`, `self.tokens_spent = 400`, `final_outcome_reward = +1.0`.
   - `token_penalty = 0.2 * min(1.0, 400 / 2000) = 0.2 * 0.2 = 0.04`
   - `step_penalty = 0.0`
   - Terminal `reward = 1.0 - 0.04 - 0.0 = +0.96`
   - Undiscounted episode return: `-0.01 + (-0.01) + 0.96 = +0.94`.

---

## 5. Ground-Truth Leakage Audit

Every reference to `answerable` and `expected_facts` in `src/repoguard/` was traced:

| Component | Uses `answerable`? | Uses `expected_facts`? | Evidence |
|---|---|---|---|
| `StateVector` / `SignalExtractor` | **No** | **No** | `environment.py:354-356` passes only `self.current_case.question` to `SignalExtractor.compute()`. `StateVector` (`schemas.py:426-490`) has 18 retrieval/uncertainty/progress/budget/lambda features; none depend on ground truth. |
| `valid_action_mask()` | **No** | **No** | `environment.py:287-306` inspects only `current_step`, `max_steps`, `state.did_search`, `state.did_inspect`, `state.did_verify`, `evidence_pool`. |
| Retrieval (`Retriever.search`) | **No** | **No** | `environment.py:462` passes only `self.current_case.question` (`k=5`). |
| Generation prompts | **No** | **No** | `action_executor.py:551-587` formats only `repository_id`, `question`, and `evidence`. |
| `reset()` `info` dict | **Yes** (metadata) | **No** | `environment.py:373` exposes `"answerable": self.current_case.answerable` in `info` (not in the observation tensor). |
| Terminal reward (`step` / `_compute_answer_outcome`) | **Yes** | **Yes** | `environment.py:402-411, 551` uses both solely to compute `final_outcome_reward`. |
| Offline scoring (`benchmark_scoring.py`, `generation_metrics.py`) | **Yes** | **Yes** | `benchmark_scoring.py:112-164` uses both for offline evaluation metrics. |

**Conclusion:** **Zero ground-truth leakage** into policy inputs (`StateVector`), action masks, retrieval, or prompts.

---

## 6. Multiple-Claim and Partial-Credit Audit

Tracing `_compute_answer_outcome()` (`environment.py:395-423`), `extract_claims()` (`claim_extractor.py:121-154`), `verify()` (`verifier.py:267-298`), and `matches_expected_fact()` (`generation_metrics.py:71-103`):

1. **Multiple expected facts matching (`environment.py:400-405`):**
   ```python
   matched_idx: set[int] = set()
   for item in v_res.claims:
       for idx, fact in enumerate(self.current_case.expected_facts):
           if idx not in matched_idx and _matches_fact(fact, item, index):
               matched_idx.add(idx)
               break
   ```
   - **One claim -> multiple facts?** No. The `break` at `L405` ensures each `ClaimVerdict` matches at most **one** unmatched expected fact.
   - **Duplicate claims inflating reward?** No. `extract_claims()` deduplicates claims via `dict.fromkeys(...)` (`claim_extractor.py:154`), and `matched_idx` is a `set[int]` (`L400`) so the same expected fact index cannot be counted twice.
2. **Partial credit proportionality (`environment.py:417-418`):**
   - `round(0.5 * (matched_facts / max(1, required_facts)), 4)` is strictly proportional to `matched_facts / required_facts` in `(0.0, 0.5]`.
   - Even if `matched_facts == required_facts`, if any extra claim is `UNVERIFIABLE` (`all_verified == False`), the answer misses `+1.0` (`L413`) and falls into partial credit `+0.5` (`L417-418`).
3. **Irrelevant additional claims:**
   - **If verified** (`VERIFIED`) alongside all expected facts: `all_verified` remains `True`, so the answer still gets `+1.0` (no penalty for extra verified claims).
   - **If verified** (`VERIFIED`) with `matched_facts == 0` and `required_facts > 0`: penalized via `-0.1 * min(lambda, 2.0)` (`L419-420`).
   - **If unverifiable** (`UNVERIFIABLE`) with `matched_facts == 0`: penalized via `-0.2 * min(lambda, 2.5)` (`L421-423`).
   - **If refuted** (`REFUTED`): `has_refuted == True` overrides **all** matched facts (`L410-411`), assigning `-lambda` (up to `-5.0`).
4. **Zero expected facts (`required_facts == 0`):**
   - On `answerable=True` with `required_facts == 0`, line `414` (`or (required_facts == 0 and all_verified)`) awards **`+1.0`** if **any** single structural claim is extracted and verified — even if that claim is trivial or unrelated (e.g., `"File pkg/__init__.py exists"`).
5. **Inconclusive verification:**
   - `verify()` marks ambiguous symbols, unresolved calls, unindexed files, or semantic assertions as `VerdictStatus.UNVERIFIABLE` (`verifier.py:80-85, 119-125, 169-174, 206-240`).
   - In `_compute_answer_outcome()`, `UNVERIFIABLE` prevents `all_verified == True` (`L396-398`), routing `matched_facts == 0` to `-0.2 * min(lambda, 2.5)` (`L423`) — identical to zero-claim answers and explicit LLM abstentions.
6. **Negated claims after Phase 1:**
   - `extract_claims()` skips negated contexts (`claim_extractor.py:129-145`) rather than emitting negative-polarity `Claim` objects.
   - Consequently, a response consisting solely of negated statements (e.g., `"Function foo is not defined in bar.py."`) yields `claims = []`, and `_compute_answer_outcome()` routes it to `-0.2 * min(lambda, 2.5)` (`answerable=True`) or `-lambda` (`answerable=False`).

---

## 7. Phase 2 Integration Audit

| Check | Status | Verified Behaviour & Code Location |
|---|---|---|
| `EXPLICIT_LLM_ABSTAIN` skips claim extraction in `_compute_answer_outcome()` | **Pass** | `environment.py:387-393` only calls `extract_claims()` when `gen_outcome == SUBSTANTIVE_ANSWER`. |
| `EXPLICIT_LLM_ABSTAIN` skips claim extraction in `execute_verify()` | **Pass** | `action_executor.py:399-418` returns early with `claim_count=0`, `zero_claims=True`, `generation_outcome="explicit_llm_abstain"`. |
| `EMPTY_OR_MALFORMED` skips claim extraction in `_compute_answer_outcome()` | **Pass** | `environment.py:389-393` skips `extract_claims()` for non-substantive outcomes. |
| `SUBSTANTIVE_ANSWER` proceeds through `extract_claims()` | **Pass** | `environment.py:389-391` and `action_executor.py:420`. |
| `RLAction.ABSTAIN` remains separate | **Pass** | `environment.py:545-556` never calls `classify_generation_outcome()` and does not set `last_generation_outcome`. |
| `last_generation_outcome` and `step()` `info` consistency | **Pass (ANSWER\*) / Gap (VERIFY)** | `ANSWER*` sets `self.last_generation_outcome` (`environment.py:388`) and `info["generation_outcome"]` (`environment.py:532-536`). `VERIFY` forwards `v_action.metadata` (`environment.py:514`), which includes `generation_outcome` for non-empty drafts (`action_executor.py:408, 468`) but **omits** `generation_outcome` on empty/whitespace drafts (`action_executor.py:381-397`). |
| Any path bypassing classification to old zero-claim logic? | **Reward-level yes** | While `extract_claims()` is no longer called on `EXPLICIT_LLM_ABSTAIN` / `EMPTY_OR_MALFORMED`, `_compute_answer_outcome()` still assigns them the exact same empty `VerificationResult` and `-lambda` / `-0.2 * min(lambda, 2.5)` rewards because Phase 3 reward branching is not yet implemented. |

**Discrepancy between `action_executor.py` and `environment.py`:**
In `ActionExecutor.execute_verify()` ([`action_executor.py:381-397`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/action_executor.py#L381-L397)), empty/whitespace `draft_text` is intercepted *before* `classify_generation_outcome()`, returning `success=False` without `"generation_outcome"` in `metadata`. In `RepoGuardEnv._compute_answer_outcome()` ([`environment.py:387-388`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/src/repoguard/agent/environment.py#L387-L388)), `classify_generation_outcome()` runs first and records `GenerationOutcome.EMPTY_OR_MALFORMED` in `info["generation_outcome"]`.

---

## 8. Findings Ranked by Severity

### Critical
1. **Explicit LLM Abstention Still Penalized as Hallucination (`-lambda`) on Unanswerable Questions** (`environment.py:387-423`):
   - `EXPLICIT_LLM_ABSTAIN` on `answerable=False` skips `extract_claims()` (Phase 2), but `_compute_answer_outcome()` still enters `if not self.current_case.answerable:` (`L410-411`) and assigns `-self.current_lambda - T` (e.g., `-5.0` at $\lambda=5.0$). This crushes `Q(s, ANSWER*)` even when Qwen honestly abstains.
2. **All Zero-Claim / Non-Substantive Outcomes Collapse to Identical Penalties** (`environment.py:389-393, 410-423`):
   - `EXPLICIT_LLM_ABSTAIN`, `EMPTY_OR_MALFORMED`, `CLAIM_EXTRACTION_FAILURE`, and `UNVERIFIABLE` claims all receive identical rewards (`-0.2 * min(lambda, 2.5) - T` when `answerable=True`, `-lambda - T` when `answerable=False`), conflating honest abstention, valid non-template prose, and broken/unverifiable output.

### High
3. **`required_facts == 0 and all_verified` Grants Full `+1.0` Reward for Any Verified Claim** (`environment.py:414`):
   - On an answerable case lacking `expected_facts`, mentioning any valid symbol/file in the repo yields `+1.0 - T` regardless of whether it answers the question.
4. **Config-Code Divergence (`r_correct`, `r_abstain`, and Hardcoded Penalties)** (`configs/rl_config.yaml:16-17`, `config_loader.py:183-197`, `environment.py:416-423, 551`):
   - `configs/rl_config.yaml` defines `r_correct: 1.0` and `r_abstain: 0.0`, but `build_env_kwargs()` never passes them to `RepoGuardEnv`, and all other outcome multipliers (`0.5`, `-0.1`, `-0.2`, `-0.25`, caps `2.0`, `2.5`) are hardcoded.
5. **`EXPLICIT_LLM_ABSTAIN` vs. `RLAction.ABSTAIN` Asymmetry on `answerable=True`** (`environment.py:423, 551`):
   - `RLAction.ABSTAIN` gives `-0.25` (constant across $\lambda$), whereas `EXPLICIT_LLM_ABSTAIN` on `answerable=True` gives `-0.2 * min(lambda, 2.5) - T`: `-0.05 - T` at $\lambda=0.25$ (**better** than `RLAction.ABSTAIN`!) and `-0.50 - T` at $\lambda \ge 2.5$ (twice as harsh).

### Medium
6. **`execute_verify()` Empty-Draft Path Omits `generation_outcome` Metadata** (`action_executor.py:381-397`):
   - Empty/whitespace drafts return `success=False` before `classify_generation_outcome()`, creating an inconsistency with `_compute_answer_outcome()`.
7. **`VERIFY` Followed by `RLAction.ABSTAIN` Pays Prior Draft Token Cost** (`environment.py:490-492, 545-569`):
   - While `RLAction.ABSTAIN` itself consumes `0` tokens, episode-level `self.tokens_spent` includes any draft generated during an earlier `VERIFY` step, so `ABSTAIN` still incurs `-T`. (Consistent with episode budget accounting, but worth confirming as intended.)
8. **Single Refuted Claim Overrides All Matched Expected Facts** (`environment.py:410-411`):
   - If an answer matches `k/n` expected facts accurately but contains 1 refuted claim, `has_refuted` forces `-lambda - T` with zero partial credit.

### Low
9. **`cumulative_step_penalty` in `info` Can Mislead External Readers** (`environment.py:567-572`):
   - `step_penalty` is `0.0` on terminal steps while `cumulative_step_penalty` is logged alongside `token_penalty` in `info`; downstream consumers must know not to subtract `cumulative_step_penalty` again.

---

## 9. Comparison: Existing Behaviour vs. Proposed 9-Outcome Reward Mapping

Comparing verified current code (`environment.py`) against [`reports/pilot_20/remediation_design.md`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/reports/pilot_20/remediation_design.md) (§4):

| Outcome | Current Implemented Reward | Proposed Design Direction | Alignment Status |
|---|---|---|---|
| 1. `CORRECT_ANSWER` | `+1.0 - T` | `+1.0 - T` (retained) | **Aligned** (except `required_facts == 0` loophole) |
| 2. `PARTIALLY_SUPPORTED_ANSWER` | `+0.5 * (k / n) - T` | `+0.5 * (k / n) - T` (retained) | **Aligned** |
| 3. `UNSUPPORTED_ANSWER` | `-0.2 * min(lambda, 2.5) - T` (`ans=True`); `-lambda - T` (`ans=False`) | Mild negative (not `-lambda` on `ans=True`; distinct from `CLAIM_EXTRACTION_FAILURE`) | **Divergent** |
| 4. `REFUTED_ANSWER` | `-lambda - T` | `-lambda - T` (retained) | **Aligned** |
| 5. `EXPLICIT_LLM_ABSTAIN` | `-0.2 * min(lambda, 2.5) - T` (`ans=True`); `-lambda - T` (`ans=False`) | Near-zero (`0.0 - T`) on `ans=False`; mild negative on `ans=True` (worse than `RLAction.ABSTAIN` by `-T`) | **Critical Divergence** |
| 6. `CONTROLLER_ABSTAIN` (`RLAction.ABSTAIN`) | `0.0 - T` (`ans=False`); `-0.25 - T` (`ans=True`) | `0.0` (`ans=False`); `-0.25` (`ans=True`) | **Aligned** (when `tokens_spent == 0`) |
| 7. `CLAIM_EXTRACTION_FAILURE` | `-0.2 * min(lambda, 2.5) - T` (`ans=True`); `-lambda - T` (`ans=False`) | Small negative / neutral (avoid `-lambda` hallucination penalty) | **Divergent** |
| 8. `MALFORMED_GENERATION` (`EMPTY_OR_MALFORMED`) | `-0.2 * min(lambda, 2.5) - T` (`ans=True`); `-lambda - T` (`ans=False`) | Negative (penalize unusable output distinctly from abstention) | **Divergent** |
| 9. `INCONCLUSIVE_VERIFICATION` (`VERIFY`) | `-c_step = -0.01` (`did_verify=1.0` on `UNVERIFIABLE`, `0.0` on empty draft) | `-c_step` only (`did_verify=0.0` on inconclusive/failure) | **Partially Divergent** (`did_verify` currently set to `1.0` even when all claims are `UNVERIFIABLE`) |

---

## 10. Open Questions Requiring Design Decisions

1. **Exact reward for `EXPLICIT_LLM_ABSTAIN` on `answerable=True`:** Should it be fixed at `-0.25 - T` (matching `RLAction.ABSTAIN` minus token cost so `RLAction.ABSTAIN` strictly dominates across all $\lambda \in [0.25, 5.0]$), or a slightly larger $\lambda$-scaled penalty?
2. **Exact reward for `EXPLICIT_LLM_ABSTAIN` on `answerable=False`:** Confirm `0.0 - T` (strictly worse than `RLAction.ABSTAIN` `0.0` by `-T`, instead of `-lambda - T`).
3. **Exact reward for `CLAIM_EXTRACTION_FAILURE` vs. `EMPTY_OR_MALFORMED` vs. `UNSUPPORTED_ANSWER`:** What exact scalar/$\lambda$-scaled values should distinguish valid non-template prose (`CLAIM_EXTRACTION_FAILURE`), unusable empty output (`MALFORMED_GENERATION`), and extracted-but-unverifiable claims (`UNSUPPORTED_ANSWER`)?
4. **Config wiring:** Should `configs/rl_config.yaml` and `config_loader.py` be extended to parameterize the 9-outcome reward coefficients, or remain minimal with `RepoGuardEnv` defaults?
5. **Negated-only answers:** After Phase 1, negated sentences yield `0` claims and look identical to `CLAIM_EXTRACTION_FAILURE`. Should negated-only answers on `answerable=False` or `answerable=True` remain `CLAIM_EXTRACTION_FAILURE`, or be handled separately?
6. **Zero `expected_facts` guard:** Should `required_facts == 0 and all_verified` still award `+1.0`, or be disallowed/flagged on `answerable=True` cases?

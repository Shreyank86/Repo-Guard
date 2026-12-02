# RepoGuard — Controlled Outcome & Claim Extraction Audit

**Audit Date:** December 2, 2026  
**Audit Mode:** Strictly Read-Only (zero source files, tests, configs, checkpoints, or existing reports modified).  
**Sources:** `src/repoguard/verification/claim_extractor.py`, `src/repoguard/agent/environment.py`, `src/repoguard/agent/action_executor.py`, and `pilot20_live_run2` `step_traces.jsonl`.

---

## Part A — Claim Extraction Evaluation (Live `pilot20_live_run2` Stage B)

Inspecting all **12** `ANSWER` / `ANSWER_WITH_EVIDENCE` steps in `pilot20_live_run2` `step_traces.jsonl`:

- **Correctly extracted claims (`>=1` claim):** `1 / 12` (`8.3%`) — `python-dotenv-dotenv-in-parser` (`answer_with_evidence`, `claims=1`, `verdict='verified'`, `rew=-1.7684`), which was itself a false-positive extraction from a negated `ABSTAIN` sentence (`"ABSTAIN The provided code repository does not contain any information about the DotEnv class being defined in src/dot..."`).
- **Partially extracted claims:** `0 / 12` (`0.0%`).
- **Zero extracted claims:** `11 / 12` (`91.7%`).
  - **10 / 11** were explicit textual `ABSTAIN` responses (`txt_abs=True`) where Qwen obeyed `DIRECT_SYSTEM_PROMPT` / `EVIDENCE_SYSTEM_PROMPT` (`action_executor.py:43, 56`).
  - **1 / 11** (`schedule-ambiguous-run-pending`, `answer_with_evidence`) was non-abstention prose (`"The signature for run_pending should be def run_pending() -> None:..."`, `rew=-4.6927`) that did not match `claim_extractor.py:28-62` regexes.
- **Root Cause:** `claim_extractor.py:28-62` only matches rigid positive templates (`The class X is defined in file.py`, `Function X accepts parameter y`, etc.). In `pilot20_live_run2`, Qwen's `ANSWER*` steps produced **0** positive `+1.0` rewards—every single `ANSWER*` step received a negative reward (`-0.0914` to `-4.6927`).

---

## Part B — Controlled Outcome Semantics

| Controlled Case | RL Action | Raw LLM Response | Claims | Verifier | Ground Truth | Actual Reward (`λ=1.0`, `T=0`, `S=0`) | Expected Semantic Class | Consistent? |
|---|---|---|---|---|---|---|---|---|
| **Correct answer** | `ANSWER_WITH_EVIDENCE` | `"The class X is defined in file.py."` | `1` | `verified` | `answerable=True` | `+1.0` (`-T-S`) | Correct answer | **Yes** |
| **Partially correct** | `ANSWER_WITH_EVIDENCE` | `1/2` expected facts | `1` | `verified` | `answerable=True` | `+0.25` (`-T-S`) | Partially supported | **Yes** |
| **Unsupported answer** | `ANSWER` | `"It handles init."` | `0` | `unsupported` | `answerable=True` | `-0.20` (`-T`) | Unsupported / extraction fail | **Ambiguous** |
| **Refuted answer** | `ANSWER` | `"The class Ghost is defined in file.py."` | `1` | `refuted` | `answerable=True` | `-1.00` (`-T`) | Refuted answer | **Yes** |
| **Textual `ABSTAIN` (ans)** | `ANSWER` | `"ABSTAIN ..."` | `0` | `unsupported` | `answerable=True` | `-0.20` (`-T`) | Explicit LLM abstention | **No** (penalized as unsupported) |
| **Textual `ABSTAIN` (unans)** | `ANSWER` | `"ABSTAIN ..."` | `0` | `unsupported` | `answerable=False` | `-1.00` (`-T`) | Explicit LLM abstention | **No** (penalized as hallucination) |
| **`RLAction.ABSTAIN` (ans)** | `ABSTAIN` | N/A | N/A | N/A | `answerable=True` | `-0.25` (`-S`) | Controller abstention | **Yes** |
| **`RLAction.ABSTAIN` (unans)** | `ABSTAIN` | N/A | N/A | N/A | `answerable=False` | `0.00` (`-S`) | Controller abstention | **Yes** |

---

## Part C — Risk `λ` Sensitivity (`0.25, 1.0, 2.0, 3.0, 5.0`)

*(Outcome reward before token/step penalties `T, S`:)*

| Scenario | `λ = 0.25` | `λ = 1.0` | `λ = 2.0` | `λ = 3.0` | `λ = 5.0` |
|---|---|---|---|---|---|
| Correct (`ANSWER*`) | `+1.00` | `+1.00` | `+1.00` | `+1.00` | `+1.00` |
| Unsupported / 0 claims (`ans=True`) | `-0.05` | `-0.20` | `-0.40` | `-0.50` | `-0.50` |
| Refuted / `ans=False` (`ANSWER*`) | `-0.25` | `-1.00` | `-2.00` | `-3.00` | `-5.00` |
| Textual `ABSTAIN` (`ans=True`) | `-0.05` | `-0.20` | `-0.40` | `-0.50` | `-0.50` |
| Textual `ABSTAIN` (`ans=False`) | `-0.25` | `-1.00` | `-2.00` | `-3.00` | `-5.00` |
| `RLAction.ABSTAIN` (`ans=True`) | `-0.25` | `-0.25` | `-0.25` | `-0.25` | `-0.25` |
| `RLAction.ABSTAIN` (`ans=False`) | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` |

---

## Part D — Proposed Outcome Model & Prioritized Corrections

A clean outcome model should explicitly separate:
1. **Correct answer** (`all_verified` and `matched_facts == required_facts`)
2. **Partially supported answer** (`matched_facts > 0` and `not has_refuted`)
3. **Unsupported answer** (claims extracted but `unverifiable`)
4. **Refuted answer** (`has_refuted` or `answerable=False` with affirmative claims)
5. **Explicit LLM abstention** (line 1 starts with `ABSTAIN`)
6. **Controller abstention** (`RLAction.ABSTAIN`)
7. **Claim extraction failure** (non-abstention prose with `0` extracted claims)

### Prioritized Corrections Before Next Training Experiment
1. **Separate Explicit LLM `ABSTAIN` from Unsupported/Hallucinated Answers:** Do not penalize Qwen's textual `ABSTAIN` with `-λ` (up to `-5.0`) on unanswerable questions; either map it to abstention semantics or remove `"write ABSTAIN"` from `ANSWER*` prompts so `RLAction.ABSTAIN` owns abstention.
2. **Increase Training Horizon Beyond 20 Episodes:** `batch_size=32` and `target_update_interval=100` require >100 transitions/updates to overcome initial `Q(s, ABSTAIN)` bias.
3. **Improve Claim-Extraction Yield on Answerable Prose:** Expand `claim_extractor.py` or tighten `v2_structural` formatting instructions so valid Qwen answers extract claims and earn `+1.0` instead of `-0.2 * min(λ, 2.5)`.

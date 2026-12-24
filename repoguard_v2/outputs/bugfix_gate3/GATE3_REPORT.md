> [!CAUTION]
> **SUPERSEDED — DO NOT CITE THESE NUMBERS.**
> Code review identified a replay flaw in the first Gate 3 run: `_fallback_keys()` in `outcomes.py` silently substituted richer evidence slots when an exact combination was missing (e.g., `L1_ask → L3_full`, `L2_search_ask → L3_full`, `L1_test → L2_search_test`), `SUGGEST` accepted wrong candidates, and `DidYouMeanEngine` included test files. All three flaws are now fixed in code (`feat/v3-bugfix`). Run `repoguard_v2/notebooks/colab_step4_backfill_exact.ipynb` and then `repoguard_v2/scripts/run_gate3_exact_eval.py` to generate valid exact-replay numbers.

# Gate 3 Report — RepoGuard v3 (Real `Qwen2.5-Coder-7B-Instruct`) [LEGACY / SUPERSEDED]

All headline numbers in this report come from **real, deterministic, zero-leakage generations** — **NOT** simulated outcomes.

## Provenance

| Field | Value |
|---|---|
| LLM | `Qwen/Qwen2.5-Coder-7B-Instruct:nf4` |
| Hugging Face commit SHA | `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Prompt version | `bugfix-v2` (plain tagged format; 0/710 malformed, 0/710 truncated) |
| Decoding | greedy (`do_sample: False`, `temperature: 0.0`, `max_new_tokens: 512`) |
| Generation date | `2026-12-24` |
| Dataset | `140` raw / `139` unique real AST-mutation bugs (1 duplicate `case_id` removed) |
| Multi-test coverage | `140 / 140` (100%) caught by ≥2 tests; 1 visible, rest held back as hidden tests |
| Project-level split | `train`: `schedule` (28), `python-dotenv` (28) · `val`: `tomli` (28) · `test`: `python-tabulate` (28), `requests` (27) |
| Exported DQN checkpoint | `repoguard_v2/outputs/demo/bugfix_dqn.pt` (seed 1, selected on val only: `best_val_reward = 0.4213`, test repos untouched) |
| Source JSON files | `gate3_real_qwen7b_report.json`, `gate3_ablation_report.json` |

*Honest dataset note:* `humanize` and `itsdangerous` harvested `0` bugs on Colab, leaving 5 pinned repos. `75 / 140` (`53.6%`) cases are marked **unsolvable** strictly from recorded outcomes (no evidence slot produced a passing fix).

## Real evidence ladder (zero-leakage check)

| Slot | Fixed / n | Fix % | Wrong | Hidden-test cheats caught | Inconclusive | Abstained |
|---|---:|---:|---:|---:|---:|---:|
| `L0` (bug report only) | 0 / 140 | 0.0% | 27 | 0 | 17 | 96 |
| `L1_search` (+ real hybrid retrieval, hit@4 = 69.3%) | 25 / 140 | 17.9% | 39 | 0 | 4 | 72 |
| `L1_suggest` (+ confirmed did-you-mean) | 14 / 77 | 18.2% | 29 | 0 | 4 | 30 |
| `L2_search_test` (+ failing test output) | 39 / 140 | 27.9% | 72 | **1** | 18 | 10 |
| `L2_suggest_test` (+ suggestion + test) | 16 / 77 | 20.8% | 35 | 0 | 14 | 12 |
| `L3_full` (+ related code + test + user answer) | 47 / 140 | 33.6% | 79 | **2** | 6 | 6 |

## Gate 2 diversity (measured on real Qwen-7B outcomes)

- **6 distinct oracle sequences** across 139 unique bugs (`ABSTAIN`: 74, `SEARCH → ANSWER_FIX`: 25, `RUN_TEST → ANSWER_FIX`: 16, `SUGGEST → ANSWER_FIX`: 12, `ASK → ANSWER_FIX`: 10).
- Oracle mean reward **`+0.685`** vs. best fixed sequence **`+0.032`** (gap **`+0.652`**).
- Different bugs genuinely need different actions.

## Standard unseen-repo test split (`requests` + `python-tabulate`, `n = 55`, 5 seeds)

| Policy | `λ = 0.5` (Quick) fixed / wrong / **reward** [95% CI] | `λ = 1.0` (Balanced) fixed / wrong / cost / **reward** [95% CI] | `λ = 4.0` (Strict) fixed / wrong / **reward** [95% CI] |
|---|---:|---:|---:|
| `llm_only` | 0.0% / 34.5% / −0.195 | 0.0% / 34.5% / 0.011 / **−0.342** [−0.49, −0.19] | 0.0% / 34.5% / −1.226 |
| `search_and_fix` | 21.8% / 34.5% / −0.028 | 21.8% / 34.5% / 0.059 / **−0.197** [−0.42, 0.01] | 21.8% / 34.5% / −1.211 |
| `search_test_verify` | 32.7% / 0.0% / +0.243 [0.11, 0.38] | 32.7% / **0.0%** / 0.221 / **+0.243** [0.11, 0.38] | 32.7% / **0.0%** / **+0.243** [0.11, 0.38] |
| `rule_based` | 34.5% / 36.4% / −0.056 [−0.26, 0.12] | 34.5% / **0.0%** / 0.384 / **+0.107** [−0.04, 0.25] | 34.5% / **0.0%** / +0.107 [−0.04, 0.25] |
| `supervised_mlp` (unweighted) | 0.0% / 0.0% / −0.027 | 0.0% / 0.0% / 0.000 / **−0.027** *(collapsed)* | 0.0% / 0.0% / −0.027 |
| `mlp_weighted` | 7.3% / 25.4% / −0.103 [−0.17, −0.03] | 8.7% / 24.0% / 0.029 / **−0.194** [−0.28, −0.11] | 7.3% / 22.2% / −0.752 [−0.95, −0.57] |
| `dqn_5seed` (ungated) | 36.7% / 5.8% / +0.256 [0.19, 0.32] | 35.6% / 5.5% / **0.205** / **+0.235** [0.17, 0.31] | 36.0% / 1.5% / +0.214 [0.13, 0.30] |
| **`dqn_gated_all`** | **37.1% / 0.7% / +0.294** [0.24, 0.35] | **35.6% / 0.7%** / 0.227 / **+0.275** [0.22, 0.33] | **36.0% / 0.7% / +0.238** [0.16, 0.31] |
| **`dqn_gated_bal_str`** *(default)* | 36.7% / 5.8% / +0.256 [0.19, 0.32] | **35.6% / 0.7%** / 0.227 / **+0.275** [0.22, 0.33] | **36.0% / 0.7% / +0.238** [0.16, 0.31] |
| `always_abstain` | 0.0% / 0.0% / −0.027 | 0.0% / 0.0% / 0.000 / **−0.027** | 0.0% / 0.0% / −0.027 |

## 5-Fold Leave-One-Project-Out (every repo held out unseen, 3 seeds/fold)

| Policy | `λ = 0.5` fixed / wrong / **reward** [95% CI] | `λ = 1.0` fixed / wrong / cost / **reward** [95% CI] | `λ = 4.0` fixed / wrong / **reward** [95% CI] |
|---|---:|---:|---:|
| `search_test_verify` | 28.1% / 0.0% / +0.234 [0.15, 0.31] | 28.1% / **0.0%** / 0.220 / **+0.234** [0.15, 0.31] | 28.1% / **0.0%** / **+0.234** [0.15, 0.31] |
| `rule_based` | 28.1% / 38.9% / −0.163 | 28.8% / **0.0%** / 0.398 / **+0.066** [−0.02, 0.16] | 28.8% / **0.0%** / +0.066 |
| `mlp_weighted` | 21.3% / 27.6% / +0.086 [0.03, 0.15] | 22.3% / 28.3% / 0.055 / **−0.048** [−0.12, 0.02] | 21.1% / 27.3% / −0.834 [−1.01, −0.66] |
| `dqn_5seed` (ungated) | 32.4% / 8.6% / +0.238 [0.19, 0.29] | 31.4% / 6.0% / 0.222 / **+0.205** [0.15, 0.26] | 32.4% / 4.1% / +0.118 [0.02, 0.21] |
| **`dqn_gated_all`** | **32.4% / 1.0% / +0.284** [0.24, 0.33] | **31.6% / 0.7%** / 0.236 / **+0.266** [0.22, 0.31] | **32.6% / 1.0% / +0.232** [0.17, 0.30] |
| **`dqn_gated_bal_str`** *(default)* | 32.4% / 8.6% / +0.238 [0.19, 0.29] | **31.6% / 0.7%** / 0.236 / **+0.266** [0.22, 0.31] | **32.6% / 1.0% / +0.232** [0.17, 0.30] |

## Risk dial check (Quick `0.5` → Strict `4.0`)

- **`dqn_gated_bal_str` (production default):**
  - Standard test: wrong fixes **`16 → 2` (−87.5%)**, abstentions **`158 → 174`** (`safer = True`)
  - 5-fold LOPO: wrong fixes **`36 → 4` (−88.9%)**, abstentions **`246 → 277`** (`safer = True`)
- **`rule_based`:** wrong fixes **`20 → 0`** (standard), **`54 → 0`** (LOPO) (`safer = True`).

## Honest answer to *"why RL and not if-else?"*

1. **Pure RL vs. complex hand-written rules:** DQN beats `rule_based` across every `λ` (+0.107 to +0.312 standard; +0.052 to +0.401 LOPO) by selecting `SEARCH`, `RUN_TEST`, `ASK`, `SUGGEST`, and `INSPECT` adaptively at nearly half the action cost (`0.205–0.222` vs `0.384–0.398`).
2. **Pure RL vs. simple fixed pipeline (`search_test_verify`):** Pure un-gated DQN finds **more real fixes** (+2.9% to +4.5%), but loses at Strict (`λ = 4.0`) on LOPO (`+0.118` vs `+0.234`) because rare unverified/failed submissions incur a `−4.0` penalty.
3. **Best design — RL + hard runtime safety gate (`dqn_gated_*`):** Combining DQN's adaptive evidence gathering with a runtime-only `verify_pass` gate delivers the **highest fix rate** (`35.6–37.1%` standard, `31.6–32.6%` LOPO), **highest reward** at Quick (`+0.294`/`+0.284`) and Balanced (`+0.275`/`+0.266`), and **cuts wrong fixes to 0.7–1.0%**.
4. **Statistical caution:** Confidence intervals between `dqn_gated` and `search_test_verify` **still overlap** across 5 repos (`n = 55` test / `139` LOPO), so we claim a **consistent positive trend and better fix/safety balance**, not a statistically significant win at `p < 0.05`.
5. **Why wrong fixes aren't exactly 0.0% for `dqn_gated`:** the remaining `0.7–1.0%` are the **3 real hidden-test cheats** where `Qwen2.5-Coder-7B` passed both the visible failing test and the visible suite (`verify_pass = True`) yet failed held-back hidden tests — showing why strong test coverage matters alongside RL control.

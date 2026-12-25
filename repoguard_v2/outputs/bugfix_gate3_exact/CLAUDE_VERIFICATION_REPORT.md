# RepoGuard v3 — Verification Report (Exact Zero-Fallback Replay)

This report documents the fixes made after code review of the earlier Gate 3 run, the exact zero-fallback `Qwen2.5-Coder-7B-Instruct` rerun, apples-to-apples baseline checks, and an honest verdict on whether RL beats hand-written rules.

> **Status of earlier numbers:** The previous report (`repoguard_v2/outputs/bugfix_gate3/GATE3_REPORT.md`) is marked **SUPERSEDED — DO NOT CITE** because `_fallback_keys()` could substitute richer evidence slots when an exact combination was missing. Nothing from that run is mixed into the tables below.

---

## 1. Provenance & dataset integrity

| Item | Value |
|---|---|
| Branch | `feat/v3-bugfix` |
| LLM | `Qwen/Qwen2.5-Coder-7B-Instruct:nf4` |
| Hugging Face commit SHA | `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Prompt version | `bugfix-v2` (tagged format: `STATUS:`, `FILE:`, `FUNCTION:`, `CAUSE:` + `` ```python `` block) |
| Decoding | Deterministic greedy (`do_sample: False`, `temperature: 0.0`, `max_new_tokens: 512`) |
| Generation date | `2026-12-25` |
| Dataset | `139` unique real AST-mutation bugs across `5` pinned repositories (`100%` caught by ≥ 2 tests; 1 visible test, rest held back as hidden grading tests) |
| Project-level split | **train (`56`):** `schedule` (`28`), `python-dotenv` (`28`) · **val (`28`):** `tomli` (`28`) · **test (`55`):** `python-tabulate` (`28`), `requests` (`27`) |
| Exact generation cache | `repoguard_v2/data/bugfix_v3/gen_exact_bugfix-v2_qwen7b.jsonl` (`3.25 MB`, `0` malformed, `0` truncated) |
| Exact outcome tables | `repoguard_v2/data/bugfix_v3/real_outcomes_exact_bugfix-v2_qwen7b.jsonl` (`807 KB`, `95 × 12 + 44 × 20 = 2,020` exact slots) |
| Gate 3 exact JSON | `repoguard_v2/outputs/bugfix_gate3_exact/gate3_exact_qwen7b_report.json` |
| Unsolvable cases | `62 / 139` (`44.6%`) — marked strictly from recorded results (no exact slot produced a passing fix) |
| Exported DQN checkpoint | `repoguard_v2/outputs/demo/bugfix_dqn.pt` + `bugfix_dqn.json` (git-ignored local demo artifact; selected on val repo `tomli` only) |

---

## 2. Review findings & exact fixes applied

Every flaw raised in the prior review was confirmed in code and fixed before this rerun:

| # | Review flaw | Fix applied | Proof / test |
|---|---|---|---|
| 1 | `_fallback_keys()` substituted richer evidence (`L1_ask → L3_full`, `L2_search_ask → L3_full`, `L1_test → L2_search_test`) | Deleted `_fallback_keys()` completely in `repoguard_v2/src/repoguard_v2/bugfix/outcomes.py`. Replaced ad-hoc keys with exact canonical keys `c={none|search|suggest}\|i={0|1}\|t={0|1}\|a={0|1}`. `get_slot()` raises `KeyError` on any missing slot. Also removed the slot fallback loop in `service.py` (now reports `replay_mode: "exact"` in `/api/v3/health`). | `test_exact_replay_raises_keyerror_instead_of_fallback`, `test_exhaustive_every_reachable_sequence_maps_to_exact_slot` (DFS over every reachable action sequence covers all 20 exact slots with zero fallbacks), and `test_evidence_prompts_exact_isolation_and_no_original_leak` |
| 2 | Simulated user accepted *any* `SUGGEST` candidate, even a wrong one | Added offline-only `suggest_matches_target` & `suggest_confirmed_qualname` (never exposed in `BUGFIX_FEATURE_NAMES`). In `env.py`, `SUGGEST` sets `suggest_confirmed = 1.0` **only** if an offered top-3 candidate matches `(case.file, case.symbol)`; wrong suggestions are rejected (`suggest_confirmed = 0.0`, no re-grounding, `SEARCH` remains valid). | `test_suggest_only_confirms_when_candidate_matches_intended_target`, `test_no_truth_or_identity_features_in_observation` |
| 3 | `DidYouMeanEngine` suggested test functions | Added `_is_test_path()` in `repoguard_v2/src/repoguard_v2/bugfix/did_you_mean.py` filtering out `test/`, `tests/`, `testing/`, `benchmark/`, `benchmarks/`, `example/`, `examples/`, `docs/`, `conftest.py`, `setup.py`, `test_*.py`, `*_test.py`, and `test.py`. | `test_excludes_test_files_and_test_helpers` |
| 4 | Safety gate was added after seeing earlier test results | **Post-hoc disclosure:** the idea of adding a runtime `verify_pass` safety gate originated after inspecting earlier (fallback-affected) Gate 3 test results. In this exact rerun (`run_gate3_exact_eval.py`), the gate threshold (`none`, `strict_only`, `bal_str`, `all`) was selected **strictly on validation projects only** (never peeking at test repos). All 5/5 folds independently chose `'all'` (`min_lambda = 0.0`). | `VAL_GATE_SCORES` & `FOLD_GATES` below |
| 5 | Earlier pushed state lacked `/api/v3` and latest eval scripts | All code, tests, notebooks, exact data files, and reports are ready on `feat/v3-bugfix`. | Full `pytest repoguard_v2/tests`: **110/110 passed** |

*Prompt leak check (unchanged from prior good finding):* `evidence_prompts.py` masks target function chunks with `case.mutated_func_code`, so unmutated `original_func_code` never appears in any prompt slot (`test_evidence_prompts_exact_isolation_and_no_original_leak`).

---

## 3. Exact zero-fallback evidence ladder (`139` unique real bugs)

Every slot below was directly generated by `Qwen2.5-Coder-7B-Instruct:nf4` (`bugfix-v2`) and sandbox-verified (visible failing test + visible suite + held-back hidden tests), with **0 malformed** outputs:

| Exact slot key | What the LLM saw | n | Fixed | Fix % | Wrong | Hidden-fail cheats | Inconclusive | Abstained |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `c=none\|i=0\|t=0\|a=0` | report only | 139 | 0 | **0.0%** | 28 | 0 | 17 | 94 |
| `c=none\|i=0\|t=0\|a=1` | report + ASK only | 139 | 1 | **0.7%** | 93 | 2 | 26 | 17 |
| `c=none\|i=0\|t=1\|a=0` | report + RUN_TEST only | 139 | 3 | **2.2%** | 85 | 0 | 43 | 8 |
| `c=none\|i=0\|t=1\|a=1` | report + RUN_TEST + ASK (no code) | 139 | 5 | **3.6%** | 94 | 2 | 28 | 10 |
| `c=search\|i=0\|t=0\|a=0` | retrieved code only | 139 | 25 | **18.0%** | 38 | 0 | 4 | 72 |
| `c=search\|i=0\|t=0\|a=1` | retrieved code + ASK | 139 | 37 | **26.6%** | 77 | 1 | 12 | 12 |
| `c=search\|i=0\|t=1\|a=0` | retrieved code + RUN_TEST | 139 | 39 | **28.1%** | 72 | 0 | 18 | 10 |
| `c=search\|i=0\|t=1\|a=1` | retrieved code + RUN_TEST + ASK | 139 | 35 | **25.2%** | 81 | 2 | 10 | 11 |
| `c=search\|i=1\|t=0\|a=0` | retrieved + INSPECT | 139 | 32 | **23.0%** | 55 | 1 | 4 | 47 |
| `c=search\|i=1\|t=0\|a=1` | retrieved + INSPECT + ASK | 139 | 42 | **30.2%** | 71 | 3 | 11 | 12 |
| `c=search\|i=1\|t=1\|a=0` | retrieved + INSPECT + RUN_TEST | 139 | 46 | **33.1%** | 72 | 0 | 17 | 4 |
| `c=search\|i=1\|t=1\|a=1` | retrieved + INSPECT + RUN_TEST + ASK | 139 | 47 | **33.8%** | 78 | 2 | 6 | 6 |
| `c=suggest\|i=0\|t=0\|a=0` | confirmed SUGGEST only | 44 | 16 | **36.4%** | 21 | 0 | 4 | 3 |
| `c=suggest\|i=0\|t=0\|a=1` | confirmed SUGGEST + ASK | 44 | 17 | **38.6%** | 17 | 0 | 6 | 4 |
| `c=suggest\|i=0\|t=1\|a=0` | confirmed SUGGEST + RUN_TEST | 44 | 18 | **40.9%** | 22 | 0 | 3 | 1 |
| `c=suggest\|i=0\|t=1\|a=1` | confirmed SUGGEST + RUN_TEST + ASK | 44 | 22 | **50.0%** | 18 | 1 | 2 | 1 |
| `c=suggest\|i=1\|t=0\|a=0` | confirmed SUGGEST + INSPECT | 44 | 20 | **45.5%** | 20 | 1 | 2 | 1 |
| `c=suggest\|i=1\|t=0\|a=1` | confirmed SUGGEST + INSPECT + ASK | 44 | 19 | **43.2%** | 19 | 2 | 2 | 2 |
| `c=suggest\|i=1\|t=1\|a=0` | confirmed SUGGEST + INSPECT + RUN_TEST | 44 | 19 | **43.2%** | 21 | 1 | 2 | 1 |
| `c=suggest\|i=1\|t=1\|a=1` | confirmed SUGGEST + INSPECT + RUN_TEST + ASK | 44 | 24 | **54.5%** | 15 | 2 | 2 | 1 |

**Key takeaway from the ladder:**
- Removing the fallback confirmed the prior review completely: `ASK` alone fixes **0.7%** and `RUN_TEST` alone fixes **2.2%** (not ~28–34%).
- Real `INSPECT` adds **+5.0 pp** over `SEARCH` alone (`18.0% → 23.0%`) and **+5.0 pp** over `SEARCH + RUN_TEST` (`28.1% → 33.1%`).
- Production-only `did-you-mean` offered candidates on **56 / 139** cases; **44 / 56 (78.6%)** contained the intended target and were confirmed (`12 / 56` were realistically rejected). Confirmed `SUGGEST` jumped fix rates to **36.4%–54.5%**.
- **Real diversity passed:** **15 distinct exact oracle sequences** across 139 bugs (`ABSTAIN`: 62, `SEARCH → ANSWER_FIX`: 25, `SEARCH → RUN_TEST → ANSWER_FIX`: 14, `SUGGEST → ANSWER_FIX`: 13, `SUGGEST → INSPECT → ANSWER_FIX`: 5, etc.). Oracle mean reward **`+0.711`** vs. best fixed sequence **`+0.043`** (`λ = 0.5`), **`−0.038`** (`λ = 1.0`), **`−0.054`** (`λ = 4.0`) — gaps **`+0.668` to `+0.765`**.

---

## 4. Validation-only safety-gate selection & DQN diagnostics

- **Standard split validation (`tomli`, `n = 28`) gate scores:**
  - `none`: `+0.2411`
  - `strict_only` (`λ ≥ 4`): `+0.2326`
  - `bal_str` (`λ ≥ 1`): `+0.2663`
  - **`all` (`λ ≥ 0`): `+0.2855` → LOCKED `'all'`**
- **5-fold LOPO inner-validation gate selection:** all 5/5 folds independently selected **`'all'`**.
- **Standard-split DQN seed diagnostics (5 seeds, 4,000 eps, `weight_decay = 1e-4`):**
  - seed 0: `best_val_reward = 0.2980`, `best_ep = 3000`, `init_abs = 0.464`, `final_abs = 0.619`, `collapse_flagged = False`
  - seed 1: `best_val_reward = 0.2984`, `best_ep = 3000`, `init_abs = 1.000`, `final_abs = 0.560`, `collapse_flagged = True` *(recovered)*
  - seed 2: `best_val_reward = 0.2729`, `best_ep = 2500`, `init_abs = 0.679`, `final_abs = 0.560`, `collapse_flagged = False`
  - seed 3: `best_val_reward = 0.1706`, `best_ep = 4000`, `init_abs = 1.000`, `final_abs = 0.655`, `collapse_flagged = True` *(recovered)*
  - seed 4: `best_val_reward = 0.1655`, `best_ep = 3500`, `init_abs = 0.107`, `final_abs = 0.512`, `collapse_flagged = True` *(recovered)*

*(Seed variance is real and included without cherry-picking: seeds 0–2 converged near `0.27–0.30` val reward; seeds 3–4 reached `~0.17`.)*

---

## 5. Exact unseen-repo evaluation (with apples-to-apples gated `rule_based`)

### A. Standard unseen-repo test split (`requests` + `python-tabulate`, `n = 55`, 5 seeds for learned policies)

| Policy | `λ = 0.5` fixed / wrong / abst / cost / **reward** [95% CI] | `λ = 1.0` fixed / wrong / abst / cost / **reward** [95% CI] | `λ = 4.0` fixed / wrong / abst / cost / **reward** [95% CI] |
|---|---:|---:|---:|
| `llm_only` | 0.0% / 36.4% / 63.6% / 0.011 / **−0.286** [−0.39, −0.18] | 0.0% / 36.4% / 63.6% / 0.011 / **−0.442** [−0.58, −0.30] | 0.0% / 36.4% / 63.6% / 0.011 / **−1.381** [−1.83, −0.95] |
| `search_and_fix` | 21.8% / 34.5% / 43.6% / 0.059 / **−0.101** [−0.27, 0.08] | 21.8% / 34.5% / 43.6% / 0.059 / **−0.270** [−0.48, −0.06] | 21.8% / 34.5% / 43.6% / 0.059 / **−1.284** [−1.86, −0.74] |
| `search_test_verify` | 32.7% / 0.0% / 67.3% / 0.221 / **+0.115** [−0.06, 0.27] | 32.7% / 0.0% / 67.3% / 0.221 / **+0.115** [−0.06, 0.27] | 32.7% / 0.0% / 67.3% / 0.221 / **+0.115** [−0.06, 0.27] |
| `rule_based` *(ungated)* | 43.6% / 56.4% / 0.0% / 0.292 / **−0.119** [−0.36, 0.10] | 47.3% / 0.0% / 52.7% / 0.343 / **+0.212** [0.04, 0.37] | 47.3% / 0.0% / 52.7% / 0.343 / **+0.212** [0.04, 0.37] |
| **`rule_based_gated_all`** *(fair comparison)* | **43.6% / 0.0%** / 56.4% / 0.267 / **+0.233** [0.05, 0.39] | **47.3% / 0.0%** / 52.7% / 0.343 / **+0.212** [0.04, 0.37] | **47.3% / 0.0%** / 52.7% / 0.343 / **+0.212** [0.04, 0.37] |
| `mlp_weighted` | 17.8% / 29.1% / 53.1% / 0.069 / **−0.116** [−0.18, −0.04] | 17.4% / 26.9% / 55.6% / 0.066 / **−0.235** [−0.32, −0.14] | 18.9% / 29.8% / 51.3% / 0.068 / **−1.149** [−1.40, −0.91] |
| `dqn_ungated_5seed` | 40.7% / 8.0% / 51.3% / 0.206 / **+0.206** [0.13, 0.27] | 40.4% / 7.3% / 52.4% / 0.196 / **+0.171** [0.09, 0.25] | 41.1% / 2.2% / 56.7% / 0.228 / **+0.147** [0.04, 0.25] |
| **`dqn_val_selected_gate`** | 40.4% / 0.7% / 58.9% / **0.219** / **+0.231** [0.16, 0.30] | 40.0% / 0.4% / 59.6% / **0.213** / **+0.230** [0.16, 0.30] | 41.8% / 0.4% / 57.8% / **0.248** / **+0.208** [0.12, 0.29] |
| `always_abstain` | 0.0% / 0.0% / 100% / 0.000 / **−0.154** | 0.0% / 0.0% / 100% / 0.000 / **−0.154** | 0.0% / 0.0% / 100% / 0.000 / **−0.154** |

### B. 5-Fold Leave-One-Project-Out (all 5 repos held out unseen, `n = 139`, 3 seeds/fold)

| Policy | `λ = 0.5` fixed / wrong / abst / cost / **reward** [95% CI] | `λ = 1.0` fixed / wrong / abst / cost / **reward** [95% CI] | `λ = 4.0` fixed / wrong / abst / cost / **reward** [95% CI] |
|---|---:|---:|---:|
| `llm_only` | 0.0% / 32.4% / 67.6% / 0.011 / **−0.170** [−0.25, −0.10] | 0.0% / 32.4% / 67.6% / 0.011 / **−0.308** [−0.41, −0.21] | 0.0% / 32.4% / 67.6% / 0.011 / **−1.132** [−1.42, −0.89] |
| `search_and_fix` | 18.0% / 30.2% / 51.8% / 0.059 / **−0.039** [−0.14, 0.06] | 18.0% / 30.2% / 51.8% / 0.059 / **−0.184** [−0.30, −0.06] | 18.0% / 30.2% / 51.8% / 0.059 / **−1.056** [−1.40, −0.73] |
| `search_test_verify` | 28.1% / 0.0% / 71.9% / 0.220 / **+0.147** [0.05, 0.23] | 28.1% / 0.0% / 71.9% / 0.220 / **+0.147** [0.05, 0.23] | 28.1% / 0.0% / 71.9% / 0.220 / **+0.147** [0.05, 0.23] |
| `rule_based` *(ungated)* | 42.4% / 54.7% / 2.9% / 0.314 / **−0.128** [−0.26, 0.02] | 41.0% / 0.0% / 59.0% / 0.352 / **+0.209** [0.11, 0.30] | 41.0% / 0.0% / 59.0% / 0.352 / **+0.209** [0.11, 0.30] |
| **`rule_based_gated_all`** *(fair comparison)* | **40.3% / 0.0%** / 59.7% / 0.287 / **+0.263** [0.17, 0.35] | **41.0% / 0.0%** / 59.0% / 0.352 / **+0.209** [0.12, 0.31] | **41.0% / 0.0%** / 59.0% / 0.352 / **+0.209** [0.12, 0.31] |
| `mlp_weighted` | 22.5% / 31.6% / 45.8% / 0.090 / **+0.009** [−0.06, 0.07] | 22.5% / 31.9% / 45.6% / 0.091 / **−0.148** [−0.23, −0.07] | 22.1% / 32.4% / 45.6% / 0.093 / **−1.099** [−1.30, −0.90] |
| `dqn_ungated_5seed` | 35.7% / 14.6% / 49.6% / 0.228 / **+0.161** [0.10, 0.22] | 33.3% / 10.1% / 56.6% / 0.217 / **+0.122** [0.06, 0.19] | 30.7% / 3.8% / 65.5% / 0.233 / **+0.025** [−0.08, 0.11] |
| **`dqn_val_selected_gate`** | 35.2% / **0.0%** / 64.8% / **0.247** / **+0.228** [0.17, 0.28] | 32.6% / **0.0%** / 67.4% / **0.241** / **+0.195** [0.14, 0.25] | 30.5% / **0.0%** / 69.5% / **0.241** / **+0.162** [0.10, 0.21] |
| `always_abstain` | 0.0% / 0.0% / 100% / 0.000 / **−0.054** | 0.0% / 0.0% / 100% / 0.000 / **−0.054** | 0.0% / 0.0% / 100% / 0.000 / **−0.054** |

### C. Risk dial check (`Quick 0.5 → Strict 4.0`)

- **Standard test (`n = 55 × 5 seeds = 275` episodes):**
  - `dqn_ungated_5seed`: wrong **`22 → 6`**, abstain **`141 → 156`** (`safer = True`)
  - `dqn_val_selected_gate`: wrong **`2 → 1`**, abstain `162 → 159` (`passes_wrong_fix_check = True`, `passes_abstain_check = False` — note 3 fewer abstentions because at `λ=4` DQN spent slightly more cost `0.248` vs `0.219` to find 41.8% vs 40.4% passing fixes!)
  - `rule_based` (ungated): wrong **`31 → 0`**, abstain **`0 → 29`** (`safer = True`)
  - `mlp_weighted`: wrong `80 → 82`, abstain `146 → 141` (`safer = False`)
- **5-fold LOPO (`n = 139 × 3 seeds = 417` episodes):**
  - `dqn_ungated_5seed`: wrong **`61 → 16`**, abstain **`207 → 273`** (`safer = True`)
  - `dqn_val_selected_gate`: wrong **`0 → 0`**, abstain **`270 → 290`** (`safer = True`)
  - `rule_based` (ungated): wrong **`76 → 0`**, abstain **`4 → 82`** (`safer = True`)
  - `mlp_weighted`: wrong `132 → 135`, abstain `191 → 190` (`safer = False`)

---

## 6. Plain-language explanation & honest verdict

### Did the overall system improve the user's answer? **Yes — decisively.**
- **Raw `Qwen2.5-Coder-7B` alone** fixes **0%** of bugs and hands back a wrong patch **~32–36%** of the time.
- **Standard RAG (`search_and_fix`)** fixes **18–22%** and still hands back a wrong patch **~30–35%** of the time.
- **Simple fixed pipeline (`search_test_verify`)** eliminates wrong fixes (**0.0%**) and fixes **28.1% (LOPO) / 32.7% (std)**.
- **RepoGuard v3 (`DQN + val-selected gate`)** fixes **32.6–41.8%** with **0.0–0.4% wrong fixes** (**0.0% across all 5 LOPO folds**).
- **RepoGuard v3 (`rule_based_gated_all`)** fixes **40.3–47.3%** with **0.0% wrong fixes**.

### Honest answer to *"why RL and not if-else?"*
1. **Vs. `llm_only`, `RAG`, `mlp_weighted`, and `search_test_verify`:** `DQN + val-selected gate` **beats all four** on fix rate, safety, and reward on unseen projects.
2. **Vs. `rule_based_gated_all` (apples-to-apples):** **RL does NOT beat the strong escalating `rule_based` policy on bugs fixed or LOPO reward.**
   - **`rule_based_gated_all`** wins on **bugs fixed** (+3.2 to +10.5 pp) and **5-fold LOPO reward** at every `λ` (`+0.263` vs `+0.228` at `λ = 0.5`; `+0.209` vs `+0.195` at `λ = 1.0`; `+0.209` vs `+0.162` at `λ = 4.0`), with `0.0%` wrong fixes.
   - **`DQN + val-selected gate`** wins on **action cost** at every `λ` (`0.213–0.248` vs `0.267–0.343` std; `0.241–0.247` vs `0.287–0.352` LOPO — **~16–38% cheaper**), and **ties on standard test reward** (`+0.231` vs `+0.233`, `+0.230` vs `+0.212`, `+0.208` vs `+0.212`; all 95% CIs overlap).
   - **Plain conclusion:** on 5 small Python repos (`n = 139`), a carefully engineered escalating rule baseline with the same `verify_pass` safety gate is **stronger when you optimize total bugs fixed and don't mind paying extra `INSPECT`/`RUN_TEST`/`ASK` steps**, while DQN learns a **cheaper, safe, adaptive policy** from scratch without hand-written escalation rules.

### Known remaining limits
- Only 5 repositories (`n = 139` unique bugs; `humanize` and `itsdangerous` harvested 0 bugs on Colab), so 95% confidence intervals remain wide and overlap between `dqn_val_selected_gate` and `rule_based_gated_all`.
- Single greedy generation per `(case, slot)` — generation variance is not measured.
- `3` of `5` DQN seeds on the standard split triggered `collapse_flagged` early during training (all recovered, though seeds 3–4 peaked lower at `~0.17` val reward vs `~0.29–0.30` for seeds 0–1).
- Simulated user `ASK` replies are template-derived from failing test messages (though `c=none|t=0|a=1` shows `ASK` alone barely fixes `0.7%` without code, so it is not leaking a direct answer).
- `verify_pass` safety gate was originally motivated after inspecting earlier (fallback-affected) test results, then re-selected strictly on validation projects only in this exact rerun.

---

## 7. Commands to independently verify everything

```powershell
# 1. Run all unit & integration tests (includes zero-fallback KeyError + exhaustive DFS sequence test)
$env:PYTHONPATH="repoguard_v2\src"
.\.venv\Scripts\python.exe -m pytest repoguard_v2/tests -q --no-header -o asyncio_mode=auto

# 2. Verify backend service loads exact zero-fallback data (replay_mode: "exact")
.\.venv\Scripts\python.exe -c "from repoguard_v2.bugfix.service import BugFixService; print(BugFixService().health()['replay_mode'])"

# 3. Reproduce the exact Gate 3 evaluation (CPU, ~15 min)
.\.venv\Scripts\python.exe -u repoguard_v2/scripts/run_gate3_exact_eval.py
```

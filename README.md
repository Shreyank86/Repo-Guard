# RepoGuard v3

> **Risk-Aware, Evidence-First Code Debugging Assistant** — RepoGuard pairs static AST code intelligence, hybrid retrieval, spectrum-based fault localization (SBFL), sandboxed test verification, and a risk-conditioned Double DQN controller on top of a frozen code LLM so developers get verified diffs or honest abstentions instead of plausible broken patches.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Backend Tests](https://img.shields.io/badge/pytest-132%20passed-brightgreen.svg)](#testing)
[![Frontend Tests](https://img.shields.io/badge/frontend-12%20passed-brightgreen.svg)](#testing)
[![Benchmark](https://img.shields.io/badge/Gate%204%20Balanced-411%20bugs%20%C2%B7%2014%20repos-0f766e.svg)](#latest-benchmark-results-gate-4-balanced)

> **Single Source of Truth for Report & IEEE Paper Authors:** Everything needed — latest benchmark numbers, curated plots, cross-version progress, theoretical improvements, **exact v3 mathematical formulas**, **system architecture**, metric definitions, and scientific disclosures — is consolidated in this `README.md`. *(Legacy docs under `repoguard_v2/docs/algorithms.md` and `architecture.md` still describe v2 Code-QA: 32 features, 6 actions, max 4 steps — do not copy those outdated specs into a v3 paper.)*

---

## Table of Contents

- [Problem Statement & Core Principles](#problem-statement--core-principles)
- [Headline Results](#headline-results)
- [Objectives](#objectives)
- [Authoritative Files to Cite](#authoritative-files-to-cite)
- [System Architecture (v3)](#system-architecture-v3)
- [Mathematical Formulations (v3)](#mathematical-formulations-v3)
- [Version Progress & Theoretical Improvements](#version-progress--theoretical-improvements)
- [Latest Benchmark Results (Gate 4 Balanced)](#latest-benchmark-results-gate-4-balanced)
- [Metric Definitions & Scientific Disclosures](#metric-definitions--scientific-disclosures)
- [Repository Structure](#repository-structure)
- [Installation, Running & Testing](#installation-running--testing)
- [Contributing & License](#contributing--license)

---

## Problem Statement & Core Principles

Coding LLMs often produce **plausible but incorrect patches** because they: (1) lack complete repository context (missing helpers, signatures, or failing tracebacks), (2) guess wrong symbols on vague or misspelled reports, (3) cannot verify runtime behavior before answering, and (4) rarely abstain when evidence is insufficient.

| Principle | Description |
| :--- | :--- |
| **Evidence-First** | Every patch is grounded in retrieved/traced repository source, AST structure, and (when permitted) sandboxed pytest results. |
| **Executable Ground Truth** | Natural language explanations are fallible; a patch is verified only when it passes real tests (including held-back hidden tests in benchmarks). |
| **Adaptive Risk-Sensitive Control** | One risk-conditioned Double DQN policy decides step-by-step how much evidence to gather and when to answer or abstain under user strictness λ. |
| **Hard Safety Separation** | RL learns *efficiency and evidence selection*; a deterministic runtime `verify_pass` safety gate blocks unverified or failing patch submission. |
| **Hardware Pragmatism** | Runs on a single developer laptop (e.g., 6 GB VRAM RTX 3050 / 24 GB RAM) via a plug-and-play `ModelHost` (remote Colab Qwen-7B 4-bit NF4 with local Qwen-3B failover or offline simulator). |

---

## Headline Results

**Business value:** developers get fixes that have been checked, spend less time on wrong suggestions, and use less computing per bug.

DQN controller, Balanced setting (λ = 1.0), highest first:

| Result | Score | Test |
| :--- | ---: | :--- |
| Proposed fixes that were correct | **100%** (315/315) | Standard split |
| Unsolvable bugs correctly declined | **100%** (405/405) | Standard split |
| Attempts with no wrong fix | **100%** (870/870) | Standard split |
| Attempts with no wrong fix | **95.4%** (1176/1233) | Unseen projects |
| Unsolvable bugs correctly declined | **92.4%** (585/633) | Unseen projects |
| Proposed fixes that were correct | **87.2%** (390/447) | Unseen projects |
| Solvable bugs fixed | **67.7%** (315/465) | Standard split |
| Solvable bugs fixed | **65.0%** (390/600) | Unseen projects |

On unseen projects, 87.2% of proposed fixes were correct, compared with 2.4% for the model on its own. Against hand-written rules, the DQN used about 44% fewer tokens per bug. Rules scored higher on precision (92.3%) and solvable bugs fixed (72.0%) on unseen projects.

---

## Objectives

1. Reduce wrong or hallucinated fixes by verifying them with tests.
2. Use an RL controller to decide each step, and compare it with rule-based and fixed strategies.
3. Decline, ask or suggest a name when a reliable fix is not possible.
4. Let the user choose how strict the system should be.
5. Provide a simple chat interface that runs on modest hardware.

### Expected and achieved outcomes (unseen projects, Balanced)

| Expected | Achieved (DQN) |
| :--- | :--- |
| Avoid wrong fixes | No wrong fix in 95.4% of attempts |
| Decline unsolvable bugs | 92.4% declined |
| Propose correct fixes | 87.2% of proposed fixes correct |
| Fix solvable bugs | 65.0% fixed |
| Cost less than rules | 979 vs 1751 tokens per bug |

---

## Authoritative Files to Cite

| Purpose | Path |
| :--- | :--- |
| **Latest headline benchmark JSON** | `repoguard_v2/outputs/bugfix_gate4_450_balanced/gate4_450_qwen7b_report.json` |
| **Latest summary table & disclosure** | `repoguard_v2/outputs/bugfix_gate4_450_balanced/summary_table.md` |
| **Cross-version progression plot** | `repoguard_v2/outputs/bugfix_gate4_450_balanced/plots/00_version_progress.png` |
| **Curated evaluator plots (4 total)** | `repoguard_v2/outputs/bugfix_gate4_450_balanced/plots/01_*.png` … `04_*.png` |
| **Gate 4 benchmark dataset (411 injected mutation bugs)** | `repoguard_v2/data/bugfix_gate4_450/` |
| **Evaluation & plotting scripts** | `repoguard_v2/scripts/run_gate4_450_eval.py`, `plot_gate4_evaluator.py`, `plot_version_progress.py` |
| **Live app launcher & demo script** | `repoguard_v2/scripts/start_app.py`, `DEMO_SCRIPT.md` |

> Note: `repoguard_v2/outputs/bugfix_gate3_exact/*.json` remains tracked solely because `GET /api/v3/benchmarks/gate3` and its unit test serve it; do not mix Gate 3 (139 cases, 5 repos) and Gate 4 (411 cases, 14 repos) rows in the same table without labeling sample size.

---

## System Architecture (v3)

RepoGuard has **two aligned architectures** sharing the same trained Double DQN weights, 36-dim observation encoder, `verify_pass` safety gate, and temp-copy sandbox verifier:

1. **Offline Frozen Benchmark Path (Gate 4):** Deterministic, zero-fallback replay of real `Qwen/Qwen2.5-Coder-7B-Instruct` (`nf4`, rev `c03e6d358207`, prompt `bugfix-v2`) outcomes for reproducible RL research.
2. **Live Interactive Assistant Path (Web App):** React 19 chat workspace backed by FastAPI + SSE streaming, SQLite persistence, plug-and-play Colab/local failover LLM, full-function context expansion, tests-first SBFL tracing, and whole-line `SEARCH/REPLACE` patching (`bugfix-live-edit-v1`).

> **Live app:** with failing tests, the app traces the bug directly (SBFL) without the DQN or the strictness setting. The DQN drives the other requests.

### High-Level Architecture

```mermaid
flowchart TB
    subgraph UI["Frontend Workspace (React 19 + Vite + Tailwind 4)"]
        Chat["Chat Page (SSE stream, diff, badge, Show steps)"]
        Pages["Projects · Analytics · Settings · About"]
    end

    subgraph API["FastAPI Backend (repoguard_v2)"]
        Router["Chat Intent Router\n(bugfix / explain / general)"]
        GUI["web_gui.py + SQLite\n(chats, projects, settings, steps)"]
        V3["bugfix/api.py (/api/v3)\nbenchmarks/gate4 & gate3"]
    end

    subgraph Core["RepoGuard v3 Core Intelligence"]
        Idx["AST Parser & RepoIndex\n(symbols, call graph, full-fn chunks)"]
        Retr["Hybrid Retriever\n(BM25 + LSA + Symbol + Structural + RRF)"]
        DYM["DidYouMeanEngine\n(SeqMatcher + TF-IDF cosine)"]
        SBFL["Live SBFL Tracer\n(pytest sys.settrace + Ochiai)"]
        DQN["Double DQN Controller\n(36 -> 64 -> 64 -> 8 + action mask)"]
        Gate["verify_pass Safety Gate\n(enforced at every strictness)"]
    end

    subgraph Exec["Isolated Execution & Model Layer"]
        SB["Temp-Copy Sandbox\n(network blocked, stripped env, timeout)"]
        Host["ModelHost Interface\n(RemoteColab -> Local 3B Failover / Sim)"]
        Edit["Patcher & Verifier\n(bugfix-live-edit-v1 SEARCH/REPLACE + AST)"]
    end

    Chat <-->|SSE + REST| GUI
    Pages <-->|REST| GUI
    Pages <-->|REST| V3
    GUI --> Router
    Router --> DQN
    DQN --> Retr
    DQN --> DYM
    DQN --> SBFL
    DQN --> Gate
    Retr --> Idx
    DYM --> Idx
    SBFL --> SB
    SBFL --> Idx
    Gate --> Edit
    Edit --> Host
    Edit --> SB
```

### Benchmark vs. Live Execution Flow

```mermaid
flowchart LR
    subgraph Bench["Frozen Benchmark Path (Gate 4 — Reproducible)"]
        B1["411 AST-Mutated Bugs\n(14 pinned repos, ≥2 tests)"] --> B2["5,940 Exact Outcome Slots\n(Qwen-7B-nf4 @ c03e6d35, bugfix-v2)"]
        B2 --> B3["BugFixEnv MDP Replay\n(zero fallbacks, hidden tests held back)"]
        B3 --> B4["Double DQN + Balanced Val Selection\n(ep 0 excluded, gate selected on val)"]
        B4 --> B5["Reports & Curated Plots\n(Std Split + 14-Fold LOPO)"]
    end

    subgraph Live["Live User Path (Prototype App)"]
        L1["Uploaded Zip/Folder\n(original kept unchanged)"] --> L2["Tests-First SBFL\n(if permitted; ≤3 suspects)"]
        L2 --> L3["Full-Fn Source Context\n+ Safe Section Trimming"]
        L3 --> L4["bugfix-live-edit-v1\n(whole-line SEARCH/REPLACE, 1 retry)"]
        L4 --> L5["AST Check + Sandbox Pytest\n+ Honest Badge (Verified / Not verified / Declined)"]
    end
```

### Component Map & Architectural Significance

| Layer | Module(s) | Responsibility | Significance |
| :--- | :--- | :--- | :--- |
| **Static Intelligence** | `ingestion/python_parser.py`, `indexing/{chunker,index_store}.py` | Two-pass AST symbol table, import & call-graph edges, complete function retrieval | Grounds every prompt, retrieval step, and edit in exact AST structure instead of naive line splitting. |
| **Multi-Signal Retrieval** | `retrieval/{bm25,dense,structured,hybrid}.py` | BM25 + LSA + symbol + structural retrieval fused via RRF (k = 60) | Combines lexical, semantic, identifier, and call-graph cues without brittle manual weight tuning. |
| **Disambiguation** | `bugfix/did_you_mean.py` | Typo/semantic symbol matching on production code (tests excluded) | Turns silent mis-targeting into explicit developer confirmation (`SUGGEST`). |
| **Fault Localization** | `bugfix/live_sbfl.py` | Call-only `sys.settrace` pytest plugin + Ochiai ranking (live path) | Pinpoints root-cause helper functions executed by failing tests even when omitted from the bug report. |
| **RL Policy** | `controller/dqn.py`, `bugfix/{env,features}.py` | Risk-conditioned Double DQN with action masking over 36-dim state | Adapts evidence-gathering depth to bug difficulty and λ, saving steps & tokens (`3.9–4.1` vs `5.2` steps). |
| **Safety Gate** | `bugfix/controller_baselines.py` (`with_verify_safety_gate`) | Blocks unverified or failing patch submission | Separates *learned efficiency* (RL) from *hard safety* (runtime verification): `0/870` wrong fixes on Gate 4 std split. |
| **Isolated Sandbox** | `bugfix/sandbox.py`, `bugfix/verifier.py` | Temp copy, stripped env, outbound socket block, timeout, AST syntax check | Leaves the original project unmodified; asks user permission before executing project tests *(not full OS-container isolation)*. |
| **Plug-and-Play LLM** | `llm/host.py`, `scripts/colab_llm_server.py` | Unified `ModelHost`: Remote Colab Qwen-7B → Local Qwen-3B failover / `SimulatedHost` | Runs real 7B inference via Colab on laptop hardware while remaining offline-testable and disconnect-tolerant. |
| **Live Patch Engine** | `bugfix/{live_edit,live_runner}.py` | Whole-line exact `SEARCH/REPLACE`, 3-suspect SBFL loop, 1 retry each | Prevents long-function hallucination and indentation drift without altering frozen `bugfix-v2` benchmarks. |
| **Interface & Storage** | `web_gui.py`, `storage/db.py`, `frontend/src/` | React 19 chat workspace, SSE streaming, SQLite persistence, analytics, About page | Hides raw tagged output; surfaces quiet plain-language steps, diffs, and honest verification badges. |

### Honest Live Verification Badges
- **Verified by tests:** At least one test failed before the patch, passes after, and no new failures were introduced (all previously failing tests pass).
- **Not verified:** No runnable failing test exists (or dependencies are missing), *or* the patch fixed some failing tests without breaking others while unrelated failures remain — always states the reason/counts.
- **Couldn't fix (Declined):** Patch failed tests after retry, failed AST/match checks, or the controller abstained — preserves rejected draft cause & diff inside *"Show steps"*.

---

## Mathematical Formulations (v3)

Every equation below is transcribed directly from the active `repoguard_v2` source code with exact constants and theoretical significance.

### 1. Bug-Fixing MDP & Risk Encoding
*Source:* `repoguard_v2/src/repoguard_v2/bugfix/{env.py, features.py}`

```text
M = (S, A, P, R_λ, γ, T_max)
```

- **State S ⊆ [0, 1]³⁶:** 36 normalized, repo-agnostic, runtime-only features (no `case_id`, repo name, file path, symbol name, mutation type, or hidden-test information ever enters `s_t`).
- **Actions A (8 discrete):** `{SEARCH, INSPECT, RUN_TEST, ASK, SUGGEST, VERIFY_FIX, ANSWER_FIX, ABSTAIN}`
- **Discount & horizon:** `γ = 0.99`, `T_max = 6` (at step `t = T_max - 1`, only terminal actions `{ANSWER_FIX, ABSTAIN}` are valid).
- **Log-uniform risk sampling during training** (`[λ_min, λ_max] = [0.25, 4.0]`; eval grid `{0.5, 1.0, 4.0}`):

```text
λ ~ exp( Uniform( ln(λ_min), ln(λ_max) ) )

λ_norm = clip( ln(max(λ, 1e-6) / λ_min) / ln(λ_max / λ_min),  0,  1 )
```

- **Bounded feature scalings:**

```text
report_length_norm  = min(words, 60) / 60
evidence_count_norm = min(#chunks, 8) / 8
step_fraction       = min(1, t / T_max)
tokens_norm         = min(1, tokens / 6000)
```

*Significance:* Log-uniform sampling lets **one single network** learn an entire continuous family of risk-sensitive policies conditioned on `λ_norm`, while zero-leakage `[0, 1]` features ensure generalization to unseen repositories.

### 2. Risk-Sensitive Reward & Decision-Theoretic Threshold
*Source:* `repoguard_v2/src/repoguard_v2/bugfix/env.py` (`bugfix_terminal_reward`, `bugfix_answer_threshold`)

```text
r_t = R_term(o, λ) · I[done]  −  ( c(a_t) + c_tok · Δtok_t / 1000 )

R_term(o, λ) =
  +1.0                      if o = fixed  (passes visible + hidden tests)
  −λ · (1.0 + 0.25) = −1.25λ   if o = wrong_fix_hidden_fail
  −λ · 1.0          = −λ       if o ∈ {wrong_fix, malformed}
  −λ · 0.6          = −0.6λ    if o = inconclusive
  +0.5                      if o = abstain_correct  (unsolvable)
  −0.5                      if o = abstain_false    (solvable)
```

**Action & token costs:** `SEARCH = 0.02`, `INSPECT = 0.03`, `SUGGEST = 0.05`, `VERIFY_FIX = 0.07`, `RUN_TEST = 0.08`, `ASK = 0.10`, token cost `c_tok = 0.04` per 1k tokens (charged once per unique slot).

**Minimum confidence threshold** for `ANSWER_FIX` to beat `ABSTAIN` on a solvable case (`r_fixed = 1.0`, `s_w = 1.0`, `a = −R_abstain_false = 0.5`):

```text
p*(λ) = clip( (λ · s_w − a) / (r_fixed + λ · s_w),  0,  1 )

p*(0.5) = 0.00     p*(1.0) = 0.25     p*(4.0) = 0.70
```

*Significance:* Explicitly prices safety (wrong-fix penalty scales with λ), honesty (abstaining on unsolvable bugs pays `+0.5`), human effort (`ASK` costs more than `SEARCH`), and reward hacking (hidden-test failures incur an extra `−0.25λ`).

### 3. Masked Double DQN Controller
*Source:* `repoguard_v2/src/repoguard_v2/controller/dqn.py` (`DQNAgent`)

- **Network:** MLP `36 → 64 → 64 → 8` (ReLU); target network `Q_target` synced every `C = 250` updates.
- **Masked ε-greedy exploration** (`ε_start = 1.0`, `ε_end = 0.05`, `N_decay = max(4000, 2E)` in Gate 4):

```text
ε(n) = ε_start + min(1, n / N_decay) · (ε_end − ε_start)

a    = argmax_{a' ∈ A_valid(s)} Q_online(s, a')
```

- **Masked Double DQN Bellman target:**

```text
a* = argmax_{a' ∈ A_valid(s')} Q_online(s', a')

y  = r + γ · (1 − d) · I[A_valid(s') ≠ ∅] · Q_target(s', a*)
```

- **Huber (Smooth L1) TD loss:**

```text
L(θ) = E_{(s, a, r, s', d, m') ~ D} [ SmoothL1( Q_online(s, a) − y ) ]
```

Optimized with Adam (`lr = 1e-3`, weight decay `1e-4`), buffer `25,000`, warmup `500`, batch `64`, gradient norm clip `‖∇L(θ)‖₂ ≤ 10.0`.

*Significance:* Decoupling action selection (`Q_online`) from evaluation (`Q_target`) eliminates plain DQN overestimation bias (which causes risky over-submission under high λ); masking removes wasted illegal transitions; Huber loss + clipping stabilize learning across asymmetric penalties (`+1.0` vs `−5.0`).

### 4. Class-Balanced Validation Selection & Runtime Safety Gate
*Sources:* `repoguard_v2/scripts/{run_gate3_real_eval.py, run_gate4_450_eval.py}`, `repoguard_v2/src/repoguard_v2/bugfix/controller_baselines.py`

```text
S_val(π) = 0.5 · ( mean(R on V_solvable) + mean(R on V_unsolvable) )
           (fallback: overall mean if one set is empty)

selected_checkpoint = argmax_{e ∈ E, e > 0} S_val(π_e)   (never selects untrained episode 0)
```

**`verify_pass` safety gate** (candidate thresholds `λ_min ∈ {none, 4.0, 1.0, 0.0}`): when `λ ≥ λ_min`, forces `VERIFY_FIX` before `ANSWER_FIX`, and converts `ANSWER_FIX` to `ABSTAIN` if `verify_pass != 1`.

*Significance:* Under class-imbalanced validation (Gate 4 val is `76.3%` unsolvable), raw mean reward scores trivial `always_abstain` positively (`+0.263`), causing untrained `ep=0` checkpoints to win. Under balanced scoring `S_val`, `always_abstain` always scores **`0.0`** regardless of skew (`0.5 × 0.5 + 0.5 × (−0.5) = 0`).

### 5. Hybrid Code Retrieval (BM25 + LSA + Symbol + Structural + RRF)
*Sources:* `repoguard_v2/src/repoguard_v2/retrieval/{bm25.py, dense.py, structured.py, hybrid.py}`

- **Okapi BM25** (`k1 = 1.5`, `b = 0.75`):

```text
BM25(q, D) = Σ_{t ∈ set(q)} IDF(t) · [ f(t, D) · (k1 + 1) ] / [ f(t, D) + k1 · (1 − b + b · |D| / avgdl) ]

IDF(t)     = ln( 1 + (N − n(t) + 0.5) / (n(t) + 0.5) )
```

- **Offline LSA dense similarity** (`k ≤ 128` SVD components, L2-normalized rows):

```text
w_{i,t}    = (1 + ln(tf_{i,t})) · ( ln((1 + N) / (1 + df_t)) + 1 )
X          ≈ U_k · Σ_k · V_kᵀ
LSA(q, Di) = d_i · q̂    (cosine similarity in normalized k-dim space)
```

*(Optional neural drop-in: `sentence-transformers/all-MiniLM-L6-v2`.)*
- **Symbol & structural scores:** Exact match resolving to `h` symbols scores `1 / √h`; near-miss (`SequenceMatcher ≥ 0.75`) scores `0.8 × sim`; suppressed on `"callers"` intent. Call-graph scores: callers `1.0`, target `1.0`, callees `0.7`, parent class `0.5`, named file `0.4`, module imports `1.0`.
- **Normalized Reciprocal Rank Fusion** (`k = 60`, deduplicating `#part1/#part2` windows):

```text
RRF(d) = min( 1.0,  [ Σ_{m ∈ M_active} 1 / (k + rank_m(d)) ] / [ |M_active| / (k + 1) ] )
```

*Significance:* Pure-rank fusion combines unbounded BM25, `[−1, 1]` cosine similarity, and `[0, 1]` graph signals on a calibrated `[0, 1]` scale fed straight into DQN risk features (`retr_top1`, `retr_margin`).

### 6. "Did You Mean" Suggestion Engine
*Source:* `repoguard_v2/src/repoguard_v2/bugfix/did_you_mean.py`

For unresolved symbol `q` and production symbol `s` (tests/docs excluded):

```text
S_name(q, s) = max( SeqRatio(tail(q), s_name),  SeqRatio(flat(q), flat(s_name)) )

S_sem(q, s)  = (v_q · v_s) / ( ‖v_q‖₂ · ‖v_s‖₂ )

S_comb(q, s) = max( 0.65 · S_name + 0.35 · S_sem,  0.90 · S_name,  0.85 · S_sem )  ≥  0.48
```

*Significance:* The `max(...)` safeguard lets 1-char typos on undocumented functions pass threshold via `0.90 · S_name`, while conceptual matches surface renamed helpers via `0.85 · S_sem`; always requires explicit user confirmation (max 3 candidates).

### 7. Live Spectrum-Based Fault Localization (SBFL)
*Source:* `repoguard_v2/src/repoguard_v2/bugfix/live_sbfl.py`

From call-only `sys.settrace` pytest coverage (`e_f` failing tests calling `f`, `e_p` passing tests calling `f`, total failing `F`, total passing `P`, `n_f = max(0, F − e_f)`):

| Formula | Equation | Status |
| :--- | :--- | :--- |
| **Ochiai** | `e_f / √( F · (e_f + e_p) )` | **Default** |
| **Tarantula** | `(e_f / F) / ( (e_f / F) + (e_p / P) )` | Supported |
| **DStar (`* ∈ {2, 3}`)** | `e_f^* / (e_p + n_f)` | Supported |
| **Jaccard** | `e_f / (e_f + n_f + e_p)` | Supported |

*Significance:* Pinpoints faulty internal helpers executed by failing tests in `O(calls)` with zero extra dependencies when text retrieval misses them.

### 8. Statistical Metrics & Value of Information
*Sources:* `repoguard_v2/src/repoguard_v2/bugfix/diversity.py`, `repoguard_v2/scripts/run_gate4_450_eval.py`

- **Non-parametric Bootstrap 95% CI** (`B = 1000`, seed `0`): `[ Q_0.025(r̄*),  Q_0.975(r̄*) ]` — no normality assumption for multimodal rewards.
- **Oracle Diversity / Value-of-Information Gap:**

```text
Δ_VoI(λ) = (1 / n) · Σ_{i=1..n} max_{π ∈ Π_{≤4}} R_λ(π, c_i)  −  max_{π̄ fixed} (1 / n) · Σ_{i=1..n} R_λ(π̄, c_i)
```

In Gate 4 (`λ = 1.0`): `Δ_VoI = 0.6824 − 0.0477 = +0.6347` across 18 distinct oracle sequences.

---

## Version Progress & Theoretical Improvements

![RepoGuard Cross-Version Progress](repoguard_v2/outputs/bugfix_gate4_450_balanced/plots/00_version_progress.png)

| Version | Task & Corpus | Model / Prompt | Key Change | Headline Result (λ = 1.0 unless noted) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v2 (Code-QA)** | 90 test QA items (353 total) | `Qwen2.5-Coder-3B:nf4` | Risk-conditioned DQN over AST claim checks & abstention | DQN: 54.9% cov, 8.4% halluc., **+0.403** (RAG: 35.1%, +0.094; Rule: 0.0%, +0.431) | Earlier task |
| **v3 Gate 1 (3B / 7B v1)** | 32 pilot bugs | `Qwen-3B` vs `7B` (`v1`) | Pivot to executable bug fixing with hidden tests | 3B: **6.25% fixed (2/32)**, **53.1% malformed** · 7B v1: **18.75% fixed (6/32)**, **18.8% malformed** | Archived |
| **v3 Gate 1 (7B v2)** | 32 pilot bugs | `Qwen-7B:nf4` @ `c03e6d35`, **`bugfix-v2`** | Strict plain-tagged patch grammar | **37.5% fixed (12/32)**, **0.0% malformed (0/32)** | Archived |
| **v3 Gate 2** | 32 pilot bugs (offline sim) | Real retrieval + sim | Pre-GPU oracle diversity check | 9 oracle seqs; oracle `+0.813` vs best fixed `+0.429` (`+0.385` gap) | Archived |
| **v3 Gate 3 (legacy)** | 139 bugs, 5 repos | `Qwen-7B:nf4`, `bugfix-v2` | First real 7B RL run | Std `+0.235` (5.5% wrong) · LOPO `+0.205` (6.0% wrong) *(had `_fallback_keys` leak)* | **Do not cite** |
| **v3 Gate 3 Exact** | 139 bugs, 5 repos (2,020 slots) | `Qwen-7B:nf4`, `bugfix-v2` | Zero-fallback replay, strict `SUGGEST`, prod-only DYM, `verify_pass` gate | 15 oracle seqs · Std DQN `+0.230` (0.4% wrong) vs Rule `+0.212` · LOPO `+0.195` vs Rule `+0.209` | Archived |
| **v3 Gate 4 Initial** | **411 bugs, 14 repos** (5,940 slots) | `Qwen-7B:nf4`, `bugfix-v2` | 3× corpus scale; raw mean val selection | Std DQN 37.6% solv (`+0.130`, *2/5 seeds ep=0 collapse*) · LOPO `+0.260` (37 wrong) vs Rule `+0.155` | Archived |
| **v3 Gate 4 Balanced** | **411 bugs, 14 repos** (5,940 slots) | `Qwen-7B:nf4`, `bugfix-v2` | **Balanced val selection + ep-0 exclusion** | Std DQN **`+0.296`**, **100.0% prec (315/315)**, **67.7% solv**, **0/870 wrong** (vs Rule `+0.185`) · LOPO **`+0.238`** (vs Rule `+0.155`) | **LATEST (cite)** |
| **v3 Live Pipeline** | Live uploaded projects (`validators`) | `Qwen-7B:nf4`, **`bugfix-live-edit-v1`** | Full-fn context, source-first retrieval, safe trim, whole-line `SEARCH/REPLACE`, SBFL (≤3 suspects × 1 retry), history isolation | Both `validators` repro bugs (`domain.py:52`, `email.py:63`): **`Verified by tests` (`1350 passed, 0 failed`)** *(engineering check, separate from benchmark)* | Active live path |

### Why Each Transition Improved (Theoretical Summary)
1. **v2 → v3:** Moves from static AST fact checking (cannot verify behavior) to executable test oracles with hidden tests, turning hallucination control into a verifiable sequential MDP with real information-gathering costs.
2. **Gate 1 (`3B` → `7B v1` → `7B v2`):** Scaling model capacity tripled fix rate (`6.25% → 18.75%`); enforcing the deterministic `bugfix-v2` grammar eliminated parser noise (`18.8% → 0.0%` malformed) and doubled fix rate again (`18.75% → 37.5%`), giving RL a clean transition kernel.
3. **Gate 2 & Exact Evidence Ladder:** 18 distinct oracle sequences with a `+0.6347` VoI gap prove no single fixed script is optimal across bugs.
4. **Gate 3 Legacy → Exact:** Eliminating replay fallback leakage (`_fallback_keys()`), test-file leakage in `DidYouMeanEngine`, and optimistic `SUGGEST` acceptance restored true diversity (`6 → 15` seqs); adding the runtime `verify_pass` gate cut wrong fixes from `7.3–10.1%` to `0.0–0.4%`.
5. **Gate 3 Exact → Gate 4 Initial:** Scaling 5 → 14 repos separated DQN cleanly above `rule_based` in LOPO (`+0.260` vs `+0.155`), while exposing objective hacking on the unsolvable-skewed standard validation split (`2/5` seeds collapsed to `always_abstain` at `ep=0`).
6. **Gate 4 Initial → Gate 4 Balanced:** Replacing raw mean val reward with class-balanced `S_val` and excluding `ep=0` dropped collapses from `2/5 → 0/5`, lifting standard-split DQN from `37.6%` (`+0.130`) to **`67.7%` (`+0.296`, `0/870` wrong)** in `4.09` vs `5.22` steps.
7. **Frozen Benchmark → Live Pipeline:** Adds complete-function context, source-first retrieval, callee-first related code, safe section trimming, whole-line `SEARCH/REPLACE` (`bugfix-live-edit-v1`), and tests-first SBFL (Ochiai) tracing for real multi-file projects — without touching `bugfix-v2`, benchmark data, or DQN weights.

---

## Latest Benchmark Results (Gate 4 Balanced)

- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct:nf4` @ `c03e6d358207e414f1eca0bb1891e29f1db0e242`, prompt `bugfix-v2`, greedy decoding.
- **Corpus:** `411` unique injected mutation bugs across `14` repo-disjoint repositories (`200` solvable · `211` empirically unsolvable; `5,940` exact slots, zero fallbacks).
- **Standard Split:** `train=178` (6 repos) · `val=59` (2 repos) · `test=174` (6 repos: `93` solvable, `81` unsolvable). Val-selected gate: **`all`**. Exported checkpoint: **`seed=2`** (`ep=4000`, balanced val `0.2602`).

### Held-Out Test Split (Standard split, 5 seeds)

| Policy | λ | Fix precision | Solvable fixed | Unsolv declined | Wrong fixes | Avg steps | Mean reward [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DQN (safety gate all)** | 0.5 | 100.0% (313/313) | 67.3% (313/465) | 405/405 | 0/870 | 4.04 | **+0.2955** [0.2581, 0.3298] |
| **DQN (safety gate all)** | 1.0 | 100.0% (315/315) | 67.7% (315/465) | 405/405 | 0/870 | 4.09 | **+0.2963** [0.2592, 0.3299] |
| **DQN (safety gate all)** | 4.0 | 99.7% (289/290) | 62.2% (289/465) | 405/405 | 1/870 | 3.91 | **+0.2644** [0.2267, 0.3019] |
| DQN (ungated) | 1.0 | 85.0% (313/368) | 67.3% (313/465) | 365/405 | 55/870 | 3.90 | +0.2321 [0.1877, 0.2749] |
| Rule-based (safety gate all) | 0.5 | 100.0% (70/70) | 75.3% (70/93) | 81/81 | 0/174 | 4.80 | +0.2931 [0.2028, 0.3720] |
| Rule-based (safety gate all) | 1.0 | 100.0% (66/66) | 71.0% (66/93) | 81/81 | 0/174 | 5.22 | +0.1845 [0.0951, 0.2692] |
| Rule-based (safety gate all) | 4.0 | 100.0% (66/66) | 71.0% (66/93) | 81/81 | 0/174 | 5.22 | +0.1845 [0.0951, 0.2692] |
| Rule-based (original) | 0.5 | 43.8% (71/162) | 76.3% (71/93) | 8/81 | 91/174 | 4.80 | -0.1237 [-0.2501, -0.0050] |
| Search + Test + Verify | 1.0 | 100.0% (44/44) | 47.3% (44/93) | 81/81 | 0/174 | 4.00 | +0.1243 [0.0405, 0.2042] |
| Search + Fix (no verify) | 1.0 | 36.0% (31/86) | 33.3% (31/93) | 45/81 | 55/174 | 2.00 | -0.1773 [-0.2982, -0.0560] |
| LLM only | 1.0 | 5.0% (3/60) | 3.2% (3/93) | 56/81 | 57/174 | 1.00 | -0.2840 [-0.3791, -0.1982] |

### 14-Fold Leave-One-Project-Out (3 seeds / fold; fold gates: `8 all`, `2 strict_only`, `4 none`)

| Policy | λ | Fix precision | Solvable fixed | Unsolv declined | Wrong fixes | Avg steps | Mean reward [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DQN (val-selected gate)** | 0.5 | 86.4% (401/464) | 66.8% (401/600) | 580/633 | 63/1233 | 3.96 | **+0.2631** [0.2294, 0.2963] |
| **DQN (val-selected gate)** | 1.0 | 87.2% (390/447) | 65.0% (390/600) | 585/633 | 57/1233 | 3.92 | **+0.2384** [0.2046, 0.2716] |
| **DQN (val-selected gate)** | 4.0 | 92.4% (352/381) | 58.7% (352/600) | 605/633 | 29/1233 | 4.05 | **+0.1648** [0.1223, 0.2025] |
| DQN (ungated) | 1.0 | 82.0% (387/472) | 64.5% (387/600) | 561/633 | 85/1233 | 3.73 | +0.2165 [0.1806, 0.2524] |
| Rule-based (safety gate all) | 0.5 | 93.1% (148/159) | 74.0% (148/200) | 200/211 | 11/411 | 4.83 | +0.2528 [0.1993, 0.3031] |
| Rule-based (safety gate all) | 1.0 | 92.3% (144/156) | 72.0% (144/200) | 200/211 | 12/411 | 5.26 | +0.1552 [0.0981, 0.2129] |
| Rule-based (safety gate all) | 4.0 | 92.3% (144/156) | 72.0% (144/200) | 200/211 | 12/411 | 5.26 | +0.0931 [0.0100, 0.1697] |
| Search + Test + Verify | 1.0 | 90.5% (95/105) | 47.5% (95/200) | 201/211 | 10/411 | 4.00 | +0.1125 [0.0574, 0.1644] |
| Search + Fix (no verify) | 1.0 | 30.7% (59/192) | 29.5% (59/200) | 115/211 | 133/411 | 2.00 | -0.1928 [-0.2618, -0.1134] |
| LLM only | 1.0 | 2.4% (3/126) | 1.5% (3/200) | 157/211 | 123/411 | 1.00 | -0.2301 [-0.2865, -0.1725] |

**Curated evaluator plots** (`repoguard_v2/outputs/bugfix_gate4_450_balanced/plots/`):
- `00_version_progress.png` — Cross-version evolution (Gate 1 → Gate 4 Balanced)
- `01_held_out_policy_comparison.png` — Precision, Solvable Recall, and Mean Reward (95% CI)
- `02_balanced_selection_impact.png` — Before vs. after balanced selection + all 5 per-seed bars (`seed=2` exported)
- `03_lopo_strictness_risk_dial.png` — 14-fold unseen-repo reward & wrong-fix rate across Quick/Balanced/Strict
- `04_per_repo_generalization.png` — Per-repo unseen-project precision & solvable recall

---

## Metric Definitions & Scientific Disclosures

Always label which denominator is quoted (~46.6% of held-out test cases are empirically unsolvable):
- **`fix_precision`** = `fixed / answered` (correctness among proposed patches)
- **`solvable_fixed_rate`** = `solvable_fixed / n_solvable` (recall on solvable bugs)
- **`fixed_rate`** = `fixed / n` (overall fraction across *all* episodes including unsolvable)
- **`wrong_fix_rate`** = `wrong_fixes / n` (includes hidden-test failures)
- **`unsolvable_abstain_rate`** = `unsolvable_abstained / n_unsolvable` (true decline rate)

**Mandatory disclosures for report & IEEE paper:**
1. **Post-hoc `verify_pass` safety gate:** Idea added after inspecting earlier (fallback-affected) Gate 3 test results; mode/threshold selected strictly on validation projects in Gate 3 Exact and Gate 4.
2. **Post-hoc balanced validation selection & ep-0 exclusion:** Added after inspecting the earlier Gate 4 test results and observing that 2 of 5 standard-split seeds collapsed to always-abstain at episode 0 on the `itsdangerous`-skewed validation split.
3. **Validation repo anomaly (`itsdangerous`):** In the saved Gate 4 outcomes, `itsdangerous` has `0/31` solvable cases due to pytest collection/import errors (`80` visible and `66` hidden slots). Balanced scoring mitigates its class-imbalance bias on validation, not the missing test dependency.
4. **LOPO fold gates & hidden-test failures:** LOPO selected gates per fold (`8 all`, `2 strict_only`, `4 none`), so `dqn_val_selected_gate` has non-zero wrong fixes (`57/1233` = `4.6%` at `λ = 1.0`). `rule_based (gate=all)` also retains `12/411` (`2.9%`) wrong fixes in LOPO from patches that passed visible tests yet failed held-back hidden tests.
5. **Live pipeline separation:** `bugfix-live-edit-v1` + SBFL was verified on reproduction bugs (`validators`), not yet re-benchmarked across the 411-case Gate 4 corpus.

---

## Repository Structure

```text
Repo-Guard/
├── frontend/                                # React 19 + Vite + Tailwind 4 chat workspace
├── repoguard_v2/
│   ├── configs/                             # default.yaml, repos.yaml, repos_gate4_450.yaml
│   ├── data/
│   │   ├── bugfix_gate4_450/                # Active 411-case Gate 4 exact dataset & outcomes
│   │   ├── bugfix_v3/                       # Exact runtime replay files (BugFixService)
│   │   └── bugfix_pilot/cases.jsonl         # Test fixture dependency
│   ├── docs/                                # Older docs; several describe the earlier v2 system
│   ├── notebooks/                           # Latest Colab & Kaggle Gate 4 notebooks
│   ├── outputs/
│   │   ├── bugfix_gate4_450_balanced/       # Latest report JSON, summary_table.md, 5 curated plots
│   │   └── bugfix_gate3_exact/*.json        # Served by GET /api/v3/benchmarks/gate3
│   ├── scripts/
│   │   ├── start_app.py                     # One-command launcher (checkpoint + build + serve)
│   │   ├── ensure_bugfix_checkpoint.py      # Generates outputs/demo/bugfix_dqn.pt if missing
│   │   ├── colab_llm_server.py              # Remote Colab Qwen-7B inference server
│   │   ├── harvest_gate4_450.py             # Gate 4 bug harvester
│   │   ├── run_gate4_450_eval.py            # Gate 4 training, LOPO eval & --export-demo
│   │   ├── run_gate3_real_eval.py           # Shared balanced_val_score & train_dqn helpers
│   │   ├── run_gate4b_sbfl_eval.py          # Optional SBFL localization benchmark
│   │   ├── plot_gate4_evaluator.py          # Generates 01..04 curated evaluator plots
│   │   └── plot_version_progress.py         # Generates 00_version_progress.png (uses local archive)
│   ├── src/repoguard_v2/                    # Core library (bugfix/, controller/, retrieval/, llm/, chat/, storage/)
│   └── tests/                               # 132 backend unit/integration tests
├── deployment/                              # Docker assets
├── compose.yaml                             # Container compose config
├── start-workspace.cmd                      # Windows quick launcher
├── DEMO_SCRIPT.md                           # 3-minute walkthrough guide
└── README.md                                # Single authoritative guide (this file)
```

*Included in repository:* all benchmark versions and archived outputs (`bugfix_gate2/`, `bugfix_gate3/`, `bugfix_gate3_exact/`, `bugfix_gate4_450/`, `bugfix_gate4_450_balanced/` incl. `cache/`, `bugfix_pilot/`), small DQN demo/seed checkpoints (`outputs/demo/*.pt`, `cache/*.pt`), legacy v2 datasets/docs/PDFs (`docs/results_qwen/`, `docs/results.md`, `docs/paper/`, etc.), scripts, notebooks, and planning drafts. *Only environment, secret, cache, and runtime files remain in `.gitignore`* (`.env`, `.venv/`, `node_modules/`, `dist/`, `__pycache__/`, `data/repos/`, `data/indexes/`, `outputs/runs/`, `outputs/workspace/`, `outputs/gui/`, `.vscode/`, `.agents/`).

---

## Installation, Running & Testing

### First-time setup (from the repository root, Python 3.11+ and Node.js)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".\repoguard_v2[web,llm,dev]" python-multipart
npm --prefix frontend ci
```

### One-command launch (local GUI + API on one port)

```powershell
# Windows (PowerShell)
$env:RG_GENERATOR="remote"   # or "simulated" (offline) / "qwen" (local 3B GPU)
$env:RG_REMOTE_URL="https://your-colab-tunnel.trycloudflare.com"
.\.venv\Scripts\python.exe repoguard_v2\scripts\start_app.py
```

Or run `start-workspace.cmd` on Windows. Open `http://127.0.0.1:8000/app/`. Remote Colab URLs and local fallback preferences can also be configured in **Settings**.

### Retrain Gate 4 (balanced selection, CPU-only) & export checkpoint

```powershell
$env:PYTHONPATH="repoguard_v2\src"
python repoguard_v2\scripts\run_gate4_450_eval.py `
  --outcomes repoguard_v2\data\bugfix_gate4_450\real_outcomes_exact_gate4_450_qwen7b.jsonl `
  --save-dir repoguard_v2\outputs\my_rerun `
  --export-demo
```

### Testing

```powershell
# Backend (132 tests; on a fresh copy run `repoguard2 fetch` first)
$env:PYTHONPATH="repoguard_v2\src"
.\.venv\Scripts\python.exe -m pytest repoguard_v2\tests -q

# Frontend (12 passed + TypeScript & Vite build)
npm --prefix frontend test
npm --prefix frontend run build
```

---

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).

<sub>Last updated: December 29, 2026</sub>
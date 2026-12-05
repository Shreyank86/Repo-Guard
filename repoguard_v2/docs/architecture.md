# RepoGuard 2.0 — architecture

RepoGuard answers questions about a Python repository **only when it can back the answer with
verifiable evidence**, and otherwise says it cannot answer. A small reinforcement-learning (RL)
controller decides, step by step, whether to search, inspect, verify, answer or abstain, under a
user-chosen risk setting λ (lambda).

## Information flow

```
 repository @ pinned commit
        │  ingestion/repo_loader.py      scan files, record every skipped file and why
        ▼
 AST parse (ingestion/python_parser.py)  symbols, imports, call edges (with resolution)
        │
        ▼
 index (indexing/)                       chunks with headers + symbol table + call graph
        │
 question ──► analysis.py ──► risk/features.py (question features, step 0)
        │                                   │
        ▼                                   ▼
 ┌──────────────────────── RL controller (controller/) ─────────────────────────┐
 │ state = 32 risk features + λ                                                │
 │ SEARCH  ─► retrieval/hybrid.py   BM25 + dense(LSA) + symbol + structural, RRF│
 │ INSPECT ─► retrieval/hybrid.inspect_expand  parent class, callers, callees   │
 │ VERIFY  ─► llm/ draft ─► claims/extract.py ─► verification/verifier.py      │
 │ ANSWER / ANSWER_WITH_EVIDENCE / ABSTAIN  (terminal)                         │
 └──────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
 answer + claims + per-claim verdicts + evidence ids      or      "cannot answer reliably"
```

## Components (what · why · how)

| Component | What | Why | How |
|---|---|---|---|
| `config.py`, `configs/` | One YAML config, dotted overrides, config hash | Every run is reproducible from its manifest | `load_config(path, {"dqn.episodes": 2000})`; unknown keys raise |
| `ingestion/repo_loader.py` | Fetch a pinned commit, list files | Results must refer to fixed code; nothing is silently dropped | `git fetch --depth 1 <sha>`; skipped files get a reason (binary, too_large, excluded_dir, …) |
| `ingestion/python_parser.py` | Symbols, imports, call edges from the AST | Ground truth for retrieval, verification and the benchmark comes from the code itself, not from an LLM | Two-pass `ast.NodeVisitor`; tracks local bindings so `self.x()`, `cls.x()`, module instances and imports resolve to qualified names |
| `indexing/chunker.py` | Code chunks per definition | Retrieval units must match how questions are asked (per function/class) | One chunk per function/method, class outline with bodies elided, long bodies split into overlapping windows; every chunk carries a header (file, class, signature) |
| `indexing/index_store.py` | `RepoIndex`: chunks + symbol table + call graph, saved as JSON | Fast lookups for structural retrieval and verification | `resolve()` handles aliases, re-exports and suffix matches; `callers_of` / `callees_of` |
| `analysis.py` | Parses the question (identifiers, file paths, intent, runtime cues) | Features and structural retrieval need to know what is asked about | Backticked identifiers first, then dotted / snake / camel words; regex intents |
| `retrieval/` | Four retrievers + fusion | Lexical search misses structure; structure misses wording | BM25 (k1=1.5, b=0.75); dense LSA (TF-IDF + SVD, offline); symbol lookup (exact / near match); structural (callers, callees, imports, parent class, named files); reciprocal-rank fusion (k=60) |
| `llm/` | Generator: simulated (offline) or Qwen2.5-Coder-3B (GPU), cached | The pipeline must run without a GPU, and live runs must be replayable | JSON output with `status` (`answer` / `insufficient_evidence`) and typed claims; every generation stored under a hash of prompt version + model + question + evidence |
| `claims/extract.py` | Turns the generator's output into typed claims | Verification needs atomic, checkable statements | JSON first; prose fallback with regex patterns; malformed output is flagged (`format_ok=False`) |
| `verification/verifier.py` | Checks each claim against the AST index | Prevents unsupported answers: an answer is only as good as its verified claims | Six claim types; verdict VERIFIED / PARTIALLY_VERIFIED / REFUTED / UNSUPPORTED with a reason; no claims ⇒ `NO_CLAIMS`, never VERIFIED |
| `risk/features.py` | 32 normalised features | The controller needs signals of risk, not labels | Question, retrieval, verification, progress and resource groups; retrieval/verification features are zero until the action that produces them has run (no look-ahead) |
| `controller/outcomes.py` | Outcome table per question | Training needs thousands of episodes; the LLM is frozen and deterministic | Pre-computes retrieval, draft, verification and grade at evidence levels L0/L1/L2 |
| `controller/env.py` | The MDP | Defines what the controller can do and what it costs | 6 actions, masking, ≤ 4 steps, drafts charged once per level |
| `controller/reward.py` | Reward | Must not make abstention optimal by construction (v1's failure) | Decision-theoretic: answer iff P(correct) > (λ−0.5)/(1+λ) |
| `controller/simulation.py` | Reward gate before training | Detect a reward that teaches "always abstain" before spending compute | Enumerates every action sequence per question and λ |
| `controller/dqn.py`, `reinforce.py` | Learners | Two families (value-based, policy-gradient) for a fair RL comparison | Double DQN with masking; REINFORCE with baseline + entropy |
| `controller/baselines.py` | Non-RL controllers | RL must beat simple and strong alternatives | LLM-only, RAG, RAG+verify, rule-based, confidence threshold, supervised logistic risk model |
| `evaluation/` | Metrics, reports, figures | Honest numbers | Every rate has a denominator; 0 denominator ⇒ N/A; bootstrap CIs; risk–coverage/AURC |
| `experiments/` | Runners + manifests | Never overwrite results; always know how a number was produced | New timestamped directory per run; manifest holds git state, config hash, dataset hashes, generator id |
| `benchmark/` | AST-derived questions | Gold answers that are provably right, plus traps | Templates over real symbols; traps by mutation (near-miss names, wrong paths, wrong parameters, ambiguous, runtime); audit re-verifies every gold fact |

## The "saved-outcome" environment

The generator is frozen and decodes greedily, so for one question there are only three distinct
contexts it can see: no evidence (L0), the search results (L1), and the search results plus the
inspected neighbourhood (L2). `outcomes.py` runs the full pipeline once per context and stores
everything an episode could observe. The environment replays these tables exactly, so

* training is cheap (no LLM call per episode) and exactly reproducible;
* a live-LLM run (Colab) produces tables in the same format, and training then runs on CPU;
* the controller's state still only contains what has been observed so far in the episode.

## How unsupported answers are prevented

1. **Evidence-only prompting.** In evidence mode the model is told to use only the numbered passages and to return `insufficient_evidence` otherwise.
2. **Claims, not prose.** Every structural statement must be emitted as a typed claim with an evidence id.
3. **AST verification.** Each claim is checked against the index built from the code; a contradiction is REFUTED, unverifiable dynamic behaviour is UNSUPPORTED. An answer with zero claims is never counted as verified.
4. **Risk-aware control.** The controller sees the verification outcome (verified ratio, refuted any, draft refused) before committing, and the reward makes answering worth it only when the chance of being right exceeds the λ-dependent threshold.
5. **Refusal with help.** When it abstains, the CLI points to the closest real symbols (for near-miss names).

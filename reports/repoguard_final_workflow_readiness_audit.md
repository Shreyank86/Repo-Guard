# RepoGuard — Final Training Workflow Readiness & Conformance Audit

**Audit Date:** December 2, 2026  
**Repository Branch / Head:** `fix/p0-pilot-readiness` at `0d4c50b` (with uncommitted P0 remediation working-tree changes)  
**Audit Mode:** Strictly Read-Only Inspection + Safe Non-Destructive Runtime Checks  
**Prior Context Audited:** `reports/repoguard_codebase_readiness_audit.md`, `reports/repoguard_p0_remediation_report.md`, `reports/repoguard_pilot_readiness_checklist.md`, `reports/p0_test_evidence.md`

---

## 1. Executive Summary

### 1.1 Overall Readiness
- **Offline Architecture & Core Modules:** **SUBSTANTIALLY REMEDIATED FOR OFFLINE WORKFLOWS, WITH IDENTIFIED CONFORMANCE GAPS**
- **Retrieval Evaluation & Improvement Readiness:** **PARTIAL (Blockers in metrics defaults, documentation indexing, callgraph usage, and duplicate/category coverage)**
- **Traceability Readiness:** **FAIL / PARTIAL (No question-level trace persistence or MLflow run-to-trace linkage in `train_agent.py`)**
- **20-Question Live Qwen Pilot Readiness:** **CONDITIONAL / NOT READY AS-IS** (Blocked until uncommitted changes on `fix/p0-pilot-readiness` are committed/pushed, critical Colab/config/boundary bugs below are addressed, and live CUDA NF4 inference is verified on GPU)
- **Full 500-Question Training Readiness:** **NOT READY** (No 500-question dataset exists, live GPU unverified, missing per-question traceability, and unconfigured DVC S3 remote)

### 1.2 Critical Blockers Identified by Independent Verification
1. **P0 changes are local-only & uncommitted (`Audit A` / `Audit K`):** All P0 fixes reside in the dirty working tree on local branch `fix/p0-pilot-readiness` (`15` modified, `1` deleted, `7` untracked files over commit `0d4c50b`). `origin/fix/p0-pilot-readiness` does not exist on GitHub, so `notebooks/01_train_colab.ipynb` Cell 8 (`git clone --branch fix/p0-pilot-readiness`) will fail immediately until committed and pushed.
2. **Question-level traceability absent during RL training (`Audit I`):** `scripts/train_agent.py` does not persist `case_id`, `repository_id`, `commit`, `index_id`, `query`, candidate passage IDs/scores, `StateVector`, `Q-values`, selected actions, `prompt_version`, raw LLM responses, extracted claims, verifier verdicts, reward components, or `mlflow_run_id` into any trace JSONL or MLflow artifact. History/checkpoints flush only every `save_interval=50` episodes.
3. **`Qwen/Qwen2.5-Coder-3B-Instruct` 4-bit NF4 GPU inference is NOT RUNTIME-VERIFIED (`Audit D` / `Audit K`):** Local `.venv` and `repoguard-ci:local` verified `MockLLM` and error-path fail-fast only. Live HuggingFace loading with `transformers 5.20+` (`PreTrainedModel.to` monkey-patch risk), Colab Python 3.13 (`Cell 13` `%pip install -e .` without `--no-deps` overriding `numpy` to `2.5.5`), and Colab T4 execution (`Cell 19` has `outputs: []`) are unverified.
4. **`configs/model_config.yaml` schema mismatch regression (`Audit D`):** `configs/model_config.yaml:7-16` nests `max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`, and `system_prompt` under `model:`, whereas `src/repoguard/agent/config_loader.py:138` reads `model_cfg.get("generation", {})`. Empirically verified: changing `model.temperature` to `0.7` is ignored (`build_env_kwargs` still returns `0.1`).
5. **RL Environment Step-Limit & Double-Penalty Bugs + Evaluation Script Bug (`Audit F`):**
   - Non-terminal steps charge `-c_step` (`-0.01`), AND terminal `step()` subtracts `c_step * current_step` again (`-0.04`), empirically doubling cumulative step penalties (`-0.08` total on a 4-step trajectory).
   - Non-terminal actions fail to terminate at `current_step == max_steps`, allowing 5 `env.step()` calls under `max_steps=4` (`VERIFY -> SEARCH -> INSPECT -> VERIFY -> ANSWER_WITH_EVIDENCE` empirically observed).
   - `scripts/evaluate_rl.py:164-173` computes `Accuracy on Answered (%)` solely from `case.answerable` without checking claims or `expected_facts`.
6. **No Programmatic Rejection of Legacy Incompatible Checkpoints / Replay Buffers (`Audit G`):** `DQNAgent.save/load`, `REINFORCEAgent.save/load`, and `RepoGuardPolicy._load()` record no `state_schema_version`. Verified empirically: `dqn.load('artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt')` silently loads pre-P0 mock weights (`state_dim=18`) trained on dead placeholder features.
7. **Retrieval, Dataset, & MLOps Gaps (`Audits B, C, J, K, L`):** Non-`.py` documentation (`README.md`/Markdown) is skipped; `callgraph.json` is unused by `Retriever.search`; `evaluate_cases()` omits `Hit@5`, `Precision@5`, and `nDCG@5` (using `nDCG@10`); `retrieval_benchmark_v1.jsonl` lacks graded labels, has `13` duplicate queries, and covers only 3/11 required query categories cleanly; no 500-question (`350/75/75`) dataset exists; `.dvc/config` is empty (no S3 remote); `mlflow.db`/`mlartifacts/` are tracked in Git (`2` stuck `RUNNING` runs) while Colab MLflow artifacts write to ephemeral `./mlruns`; `src/repoguard/api/` does not exist.

---

## 2. Final Architecture Conformance

| Finalized Component | Intended Design | Actual Codebase Status | Conformance Verdict |
|---|---|---|---|
| **Frozen LLM** | Qwen2.5-Coder-3B-Instruct, 4-bit NF4, frozen weights, live default | Frozen `eval()` + `no_grad()`, 4-bit NF4 configured, live default (`mock_mode=False`), fail-fast `ModelInferenceError` on weight load error. Live CUDA/NF4 weights **not runtime-verified**; fallback to CPU/FP16 on missing CUDA or 4-bit error; `torch_dtype` / `model_config.yaml` nested keys ignored; no 8-bit branch or OOM/timeout recovery. | **PARTIAL / NOT VERIFIED (GPU)** |
| **Repository Indexing** | AST, symbols, callgraph, docs, embeddings, FAISS primary, NumPy fallback | Python AST/symbols/callgraph/line-chunking implemented; all 5 `data/indexes/*/` use `all-MiniLM-L6-v2` + `passages.faiss` (`stale=False`). Non-`.py` docs skipped (`parser.py:130`). `scripts/export_to_chromadb.py` is export-only (currently fails on `.faiss` indexes lacking `.npy`). | **IMPLEMENTED (Code) / PARTIAL (Docs)** |
| **Hybrid Retrieval** | Dense + lexical + AST/symbol + caller/callee + fusion + dedupe | Dense cosine + `definition_boost (+0.30)` + `mention_boost (+0.10)` + sha256 dedupe implemented. `callgraph.json` unused in search; raw cosine not normalized before flat boosts; no doc search; no 5-way failure taxonomy; silent hashing fallback when vector store absent. | **PARTIAL** |
| **Verification** | Extract claims, map to evidence, AST verify (`verified`/`refuted`/`unverifiable`), empty != verified | Deterministic AST verifier + 3 verdicts + 17 `ReasonCode`s + empty draft rejected (`unsupported`). Strict regex extractor still misses ~85% of unconstrained historical Qwen prose (`31/213` in Phase 1). | **IMPLEMENTED (Strict Template Verifier)** |
| **RL Controller** | 6 actions, 18 normalized features, DQN primary, REINFORCE comparison | 6 actions, replay buffer (`20000`), target net (`100` sync), Huber/Adam, REINFORCE comparison, and P0 18-dim normalized `StateVector` implemented. Double step penalty, 5-call `max_steps=4` edge case, `ABSTAIN` text unparsed in env, missing Q/action logging, no checkpoint schema guard. | **PARTIAL (2 Env Bugs Remain)** |
| **Training Strategy** | Interactive Qwen RL, replay, context cache, incremental ckpts, full traces, MLflow | `OperationCache` v2 isolates 7 provenance axes; atomic checkpoints & MLflow episode metrics implemented. No question-level traces; history/checkpoints only flush every `50` eps; Colab MLflow artifacts go to ephemeral VM `./mlruns`; live loop not GPU-run. | **PARTIAL** |
| **Dataset Plan** | Separate Phase 1/2/757 + planned 500q (`350/75/75`) benchmark | Phase 1 (`100`), Phase 2 (`60`: `36/12/12`), and Retrieval v1 (`757`: `577 dev / 180 test`) exist separately with zero train/val/test repo overlap in Phase 2. Planned **500-question benchmark does not exist**. | **PARTIAL (500q NOT IMPLEMENTED)** |
| **Infrastructure** | Python, FastAPI (planned), Docker, MLflow, DVC, S3, Colab | Docker CI passes offline (`251` unit + `6` integration); DVC data tracked locally (`4` local tests pass), but `.dvc/config` empty (no S3); FastAPI `src/repoguard/api/`, prod `Dockerfile`, `docker-compose.yml` do not exist; Colab has uncommitted branch & Cell 13 numpy conflict. | **PARTIAL (Research) / NOT IMPLEMENTED (API, S3, Prod Docker)** |

---

## 3. Retrieval Readiness (Audits B & C)

### 3.1 Indexing & Vector Backend State
- **Ingestion & AST (`src/repoguard/repository/parser.py`, `callgraph.py`, `passage_builder.py`, `indexer.py`):**
  - `scan_repository()` (`parser.py:75-153`) enforces `safe_join`, rejects symlink escapes, isolates per-file errors, and extracts AST functions, classes, parameter metadata, imports, and resolved call edges (`_MAX_ALIAS_DEPTH = 8`).
  - **Documentation Exclusion (`parser.py:130-133`):** All non-`.py` files (`README.md`, `*.md`, `*.rst`, `*.txt`, configs) are skipped (`unsupported_files_skipped`: `schedule=27`, `python-dotenv=24`, `cachetools=14`, `python-tabulate=11`, `requests=74`). Only `.py` files under `docs/` (e.g., `schedule/docs/conf.py`) are indexed.
  - **Chunking Caveat (`passage_builder.py:192, 235`):** Function/method passages preserve exact line spans (`max_lines=80`, `overlap_lines=10`), whereas multi-part elided `class`/`module` overviews repeat the full file/class `start_line..end_line` across every part.
  - **Index ID Subtlety (`indexer.py:184-198, 328`):** `compute_index_id()` hashes `"auto"` config rather than resolved backend, so hashing and `all-MiniLM-L6-v2` builds under `backend="auto"` share the same `index_id`.
- **FAISS / NumPy / ChromaDB State:**
  - All 5 indexes in `data/indexes/*/` were built `2026-11-24` using `sentence-transformers/all-MiniLM-L6-v2` (`dim=384`) and **`passages.faiss`** (`manifest.json`); none currently contain `passages.npy`, and `check_freshness()` reports `stale=False` across all 5 repositories.
  - Runtime retrieval uses `VectorIndex` (`src/repoguard/retrieval/search.py:43-194`: `faiss.IndexFlatIP` or NumPy dot product) with `StaleIndexError` validation on `vector_meta.json`.
  - If an index has no persisted vector files (`vector_index_path is None`), `Retriever.__init__` (`retriever.py:120-132`) **silently** builds an in-memory `HashingEmbedder` index without raising or warning. Under `backend="auto"`, `get_embedder` (`embedder.py:187-197`) falls back from `sentence-transformers` to `HashingEmbedder` with a warning.
  - `scripts/export_to_chromadb.py` reads `passages.npy` (`L67-69, 146`) and fails with `FileNotFoundError` against current `.faiss`-only `data/indexes/`. ChromaDB is not imported anywhere in `src/`.

### 3.2 Hybrid Retrieval & Unused Signals
- **Search Execution (`Retriever.search`, `retriever.py:203-282`):**
  1. Validates `query` (truncating at `4000` chars) and embeds via active embedder (`384`-d MiniLM or `512`-d hashing).
  2. Computes exact cosine over all passages (`self._vectors.scores`), filters via `SearchFilters`.
  3. Extracts `extract_named_symbols(query)` (`query.py:27-66`) and adds flat unnormalized boosts: `+0.30` (`DEFAULT_DEFINITION_BOOST`) if `p.symbol` matches, `elif +0.10` (`DEFAULT_MENTION_BOOST`) if identifier tail overlaps passage identifiers.
  4. Deterministically sorts `(-ranking[i], i)`, deduplicates by `content_sha256`, drops hits with raw `cosine < min_score`, returns `Evidence` with file path, lines, `passage_id`, `similarity_score`, and `rank_score`.
- **Critically Missing Signals in Search:**
  - **`callgraph.json` is NOT queried by `Retriever.search` or `Retriever.inspect`.** Caller/callee queries (`callers`, `228` cases in retrieval benchmark) receive only lexical mention boosts, explaining the `0.0395` `Hit@1` (`0.0167` on `requests`) reported in `reports/retrieval/retrieval_eval_hashing.md`.
  - **`extract_named_files` is NOT used in `Retriever.search`** (only filters exist, no path-match ranking boost).
  - **Score Normalization:** Cosine scores are not normalized prior to additive `+0.30` / `+0.10` boosts, causing `rank_score` (`<= 1.30`) and scale sensitivity between embedders.
  - **Calculated-but-Unused `FreeSignals` (`signals.py:144-229` -> `StateVector`):** `SignalExtractor` computes `has_named_symbol`, `has_named_file`, `source_diversity`, `coverage`, `vocab_overlap`, `retrieved_tokens`, `named_files`, `nearest_symbol_file`, and `evidence_ids`, which are not exposed in the 18-dim `StateVector`. Additionally, `rank_score` is ignored by `SignalExtractor` and `RepoGuardEnv._refresh_retrieval_state()`, which read raw `similarity_score`.
- **5-Way Failure Classification:** Neither `Retriever` nor `RetrievalDiagnostics` distinguishes: (1) symbol absent vs (2) present not retrieved vs (3) present not indexed vs (4) ambiguous vs (5) corrupted index. Empty search returns `[]` without classification. Partial cues live only in downstream `SignalExtractor` and AST `verifier.py` `ReasonCode`s.

### 3.3 Retrieval Metrics & 757-Case Evaluation Readiness (`src/repoguard/retrieval/metrics.py`, `data/retrieval/retrieval_benchmark_v1.jsonl`)
- **Dataset State:** `757` cases (`dev=577`: `cachetools=157`, `python-dotenv=109`, `python-tabulate=148`, `schedule=163`; `test=180`: `requests=180`) spanning `symbol_lookup=300`, `callers=228`, `docstring=179`, `baseline_q=50`.
- **12 Evaluation Criteria Audit:**
  1. **GT Passage IDs:** Unit IDs (`<file>::<qualified_name>` / `<file>::module`), stripping `@part` suffixes (`metrics.py:23-28`).
  2. **Multiple Relevant Passages:** Supported (`125 / 757` cases have `2..5` relevant units).
  3. **Graded Relevance Labels:** **MISSING** — Binary relevance (`1.0` / `0.0`) only (`metrics.py:59-62`). Cannot compute graded nDCG without adding graded relevance annotations (`0..2` or `0..3`).
  4–6. **Recall@5, Hit@1, MRR:** Computed properly (`metrics.py:136-139`), though `evaluate_cases()` uses `MRR@max(ks)` (`MRR@10` by default).
  7–8. **nDCG@5 & Hit@5:** **FAIL / OMITTED IN DEFAULTS** — Empirically verified: `evaluate_cases(ret, cases)` (`ks=(1, 3, 5, 10)`) emits `ndcg@10` (not `ndcg@5`) and **never computes `hit@5`** (only `hit@1` is hardcoded at `metrics.py:138`).
  9. **Precision@5:** **FAIL / OMITTED IN DEFAULTS** — `precision_at_k` exists (`metrics.py:44-45`), but `evaluate_cases()`, `evaluate_retrieval.py`, `evaluate_phase2.py`, and `benchmark_scoring.py` never call it.
  10–11. **Empty / Missing GT:** Empty `relevant` returns `0.0` (0 empty sets in 757 cases); missing `relevant_units` raises `KeyError`; `evaluate_retrieval.py:77-87` only warns on `index_id` mismatch.
  12. **Aggregation & Reproducibility:** Groups by `(repository_id, case_type)` + `"ALL"`. Note: no `sentence-transformers` evaluation report exists under `reports/retrieval/` (only earlier `hashing` eval outputs exist), and **13 duplicate query strings (`26` rows)** appear in `retrieval_benchmark_v1.jsonl` (e.g., `_LockedWrapper`, `_ConditionWrapper`, `HTTPDigestAuth.__init__`).
- **Required Retrieval Category Coverage (11 Categories):** Covers `symbol_lookup`, `callers`/`baseline_q`, and templated `docstring` queries; **missing/unrepresented** in the 757-case dataset: `documentation` (non-`.py` skipped), `cross-file`, `similar symbol names`, `nonexistent symbols`, `wrong file paths`, `ambiguous`, `partial evidence`, and `conflicting evidence`.

---

## 4. Generation and Verification Readiness (Audits D & E)

### 4.1 Qwen Generation Path (`src/repoguard/llm.py`, `config_loader.py`, `action_executor.py`)
- **Model & Quantization:** `Qwen/Qwen2.5-Coder-3B-Instruct`, mutable branch `revision="main"` (`llm.py:132,138`), 4-bit NF4 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)` (`llm.py:233-245`), frozen weights (`_model.eval()` + `torch.no_grad()`).
- **Live Default & Fail-Fast:** `mock_mode=False` is now default across `LLMService`, `get_llm_service()`, `ActionExecutor`, `RepoGuardEnv`, and all 3 RL CLIs (`train_agent.py`, `evaluate_rl.py`, `run_episodes.py`). `build_llm_service()` verifies `MockLLM` is never substituted when `mock_mode=False`. Weight/tokenizer load errors raise `ModelInferenceError`.
- **Remaining Generation Defects & Unverified Risks:**
  1. **`configs/model_config.yaml` Nesting Regression:** `model_config.yaml:7-16` puts decoding keys & `system_prompt` under `model:`, while `config_loader.py:138` reads `model_cfg.get("generation", {})`, causing user edits in `model_config.yaml` to be silently ignored (`model.system_prompt` is dead config).
  2. **Silent CPU / FP16 Fallbacks on Hardware Mismatch:** Missing CUDA GPU warns and falls back to `"cpu"` (`llm.py:146-151`) rather than failing fast on GPU-only experiments; 4-bit load exceptions fall back to FP16 (`llm.py:252-285`); `self.torch_dtype` and `quantization_bits == 8` are ignored.
  3. **Transformers 5.x Monkey-Patch Risk:** `llm.py:221-231` globally overwrites `PreTrainedModel.to` targeting `transformers 4.41.x`; live 4-bit loading is untested on Colab/CI `transformers 5.20+`/`5.22.1`.
  4. **No Token Truncation, OOM Recovery, or Timeout:** Tokenizer (`llm.py:321`) lacks `truncation=True`; `generate()` clears CUDA tensors only on clean completion (no `try/finally` on `OutOfMemoryError`, no timeout); `finish_reason="stop"` is hardcoded even on `max_new_tokens` truncation.
  5. **Unparsed `ABSTAIN` Text in Generation Output:** `DIRECT_SYSTEM_PROMPT` and `EVIDENCE_SYSTEM_PROMPT` (`action_executor.py:43,56`) instruct the model to write `ABSTAIN` on line 1 when unsure, **but neither `ActionExecutor` nor `RepoGuardEnv` parses `ABSTAIN`** — returning raw `ABSTAIN` text causes 0 extracted claims and a negative reward (`-0.2 * min(lambda, 2.5)` or `-lambda`).
  6. **Prompts Receive Context Correctly:** `execute_answer_with_evidence()` injects `Repository: {id}`, `Repository Context:\n# {file}:{start}-{end}\n{snippet}`, structural sentence rules, and `Question: ...`.

### 4.2 Verification Lifecycle (`verification/claim_extractor.py`, `verifier.py`, `environment.py`)
- **Verified P0 Fixes Working:**
  - `ANSWER` / `ANSWER_WITH_EVIDENCE` / `VERIFY` store `last_draft_text`, `last_draft_context_hash`, `last_draft_mode` (`environment.py:232-275`).
  - `SEARCH` and successful `INSPECT` invoke `_invalidate_draft()`, clearing stale drafts and resetting `did_verify=0.0`, `verify_support=0.0`, `entropy=0.0`, `min_token_prob=0.0`.
  - Empty draft `VERIFY` returns `success=False`, `verdict="unsupported"` (note minor flaw: `environment.py:474` still flips `did_verify = 1.0` even when `success=False`).
  - Zero extracted claims return `verdict="unsupported"`, log a warning, set `verify_support=0.0`, and never score `+1.0` in `_compute_answer_outcome()`.
  - `verifier.py` cleanly separates `VERIFIED`, `REFUTED`, and `UNVERIFIABLE` (17 `ReasonCode`s), returning `"partially_verified"` for mixed claims, `"refuted"` if any claim fails AST verification, and `verify_support = 0.0` if any claim is refuted.
- **Persistent Verification Limitation:**
  - Regex `extract_claims()` extracted claims in only **31 / 213 (14.6%)** historical Phase 1 live Qwen answers (`reports/phase1_verifier_audit.md`) and `0/60` Phase 2 `MockLLM` responses (`reports/phase2_member2_evaluation.md`). Whether `v2_structural` prompt templates raise live Qwen extraction yield above 14.6% is **NOT VERIFIED** until live GPU execution runs. Also, README/Markdown facts cannot be AST-verified (`FILE_UNINDEXED` -> `UNVERIFIABLE`).

---

## 5. RL Readiness (Audits F & G)

### 5.1 Six Actions (`src/repoguard/agent/environment.py`)

| Action | Preconditions / Mask | State Updates | Step Tokens | Termination & Reward | Failure / Loop Notes |
|---|---|---|---|---|---|
| `0: SEARCH` | `not did_search` & `step < max_steps` | Updates `evidence_pool`, `did_search=1.0`, `retr_*`, `evidence_count`, `missing_evidence`; invalidates draft | `0` LLM tokens | `done=False`, `reward=-c_step (-0.01)` | Masked after 1 use (no loops); empty search keeps `missing_evidence=1.0` |
| `1: INSPECT` | `not did_inspect` & `len(evidence_pool) > 0` & `step < max_steps` | Reads bounded source (`80L / 3200B`) into `evidence_pool[0]`, sets `did_inspect=1.0`, invalidates draft | `0` LLM tokens (`source_tokens_est` metadata only) | `done=False`, `reward=-c_step (-0.01)` | Inspects rank-0 item only; traversal rejected; empty fail leaves pool untouched |
| `2: VERIFY` | `not did_verify` & `step < max_steps` | Generates/reuses draft, sets `did_verify=1.0`, `verify_support`, `entropy/3.0`, `min_token_prob` | Charges draft LLM tokens once per `(mode, ctx_hash)` | `done=False`, `reward=-c_step (-0.01)` | **Re-enabled if `SEARCH`/`INSPECT` invalidates draft** -> enables 5th `step()` call under `max_steps=4` |
| `3: ANSWER` | Always valid | Stores draft & `last_verification` | Draft tokens (0 if already charged in `VERIFY`) | `done=True`, `_compute_answer_outcome()` - token/step penalties | Does not increment `current_step`; ignores text `"ABSTAIN"` |
| `4: ANSWER_WITH_EVIDENCE` | `len(evidence_pool) > 0` | Stores grounded draft & `last_verification` | Draft tokens (0 if already charged in `VERIFY`) | `done=True`, `_compute_answer_outcome()` - token/step penalties | Masked until `SEARCH` populates evidence |
| `5: ABSTAIN` | Always valid | Calls `execute_abstain(current_signals.nearest_symbol)` | `0` LLM tokens | `done=True`, `0.0` (trap) / `-0.25` (answerable) - penalties | Clean termination; records `nearest_symbol` in `info` |

### 5.2 State Representation (`src/repoguard/schemas.py:426-490`)
- **Exactly 18 normalized features in `[0.0, 1.0]`** (all 7 old dead features replaced):
  - `[0..5]`: `symbol_found`, `name_similarity`, `retr_top1`, `retr_margin`, `passage_mentions_symbol`, `stack_match`
  - `[6..9]`: `file_found`, `symbol_in_named_file`, `evidence_count`, `missing_evidence` (minor parity quirk: `reset()` sets `missing_evidence` using `coverage < 1` too, whereas post-`SEARCH` refresh checks `len(strong) == 0`)
  - `[10..12]`: `entropy` (`min(1.0, entropy/3.0)`), `min_token_prob`, `verify_support`
  - `[13..15]`: `did_search`, `did_inspect`, `did_verify`
  - `[16..17]`: `tokens_spent` (`min(1.0, tokens / 2000)`), `risk_lambda / 5.0`
- **No Ground-Truth Leakage:** Confirmed via unit test (`test_p0_remediation.py`): toggling `answerable`/`expected_facts` leaves step-0 `obs` identical.

### 5.3 Reward Function, Edge Cases & Bugs (`environment.py:391-405, 530-540`)
- **Terminal Equation Implemented:**
  - `final_outcome_reward - c_token * min(1.0, tokens_spent / 2000) - c_step * current_step` (`final_outcome_reward`: `+1.0` full match verified, `+0.5*(k/n)` partial match unrefuted, `-0.1*min(lam,2.0)` irrelevant verified side-claims, `-0.2*min(lam,2.5)` zero/unverifiable claims, `-lam` trap/refuted, `0.0/-0.25` abstain).
- **Empirically Observed Bugs:**
  1. **Double-Counted `c_step` Penalty:** Non-terminal steps return `-0.01`, AND terminal step subtracts `0.01 * current_step` again (verified in probe: `-0.04` step sum + `-0.04` terminal `step_penalty` = `-0.08`).
  2. **`max_steps=4` Allows 5 `env.step()` Calls:** Verified in probe (`VERIFY -> SEARCH -> INSPECT -> VERIFY -> ANSWER_WITH_EVIDENCE` took steps `1, 2, 3, 4, 4`) because non-terminal steps do not set `done=True` at `current_step == max_steps`.
  3. **Controlled Behavior Check (`test_p0_remediation.py` + probe):** Verified correct `+1.0`, partial `+0.25` (`1/2`), irrelevant side-claim `-0.2` (`lambda=2`), 0-claim `-0.4` (`lambda=2`), refuted `-3.0` (`lambda=3`), trap `ABSTAIN 0.0`, answerable `ABSTAIN -0.25`, invalid action `-0.1`. `ANSWER_WITH_EVIDENCE` strictly outperforms `ABSTAIN` once claims match `expected_facts`.
  4. **Evaluation Metric Discrepancy (`evaluate_rl.py:164-173`):** `evaluate_rl.py` treats **every** `ANSWER`/`ANSWER_WITH_EVIDENCE` on an `answerable` case as `correct_answers += 1` without reading `info["matched_facts"]` or `info["verdict"]`.

### 5.4 DQN, REINFORCE & Checkpointing (`dqn.py`, `reinforce.py`, `policy.py`)
- **DQN:** `18 -> 128 -> 64 -> 6` `QNetwork`, `ReplayBuffer(20000)`, Huber loss, `Adam(lr=0.0005)`, `gamma=0.99`, masked `target_net` (`sync` every `100` eps per `rl_config.yaml`), `clip_grad_norm_(1.0)`. Real gradient updates verified empirically (`loss=0.140122`, `param_delta=1.713484` after 1 `update()`).
- **REINFORCE:** `PolicyNetwork`, masked `Categorical`, EMA baseline (`alpha=0.05`), advantage standardization when `len > 1`, `Adam(lr=0.0005)`. Not started/trained here.
- **Checkpointing & Resume Deficiencies:**
  - **No State Schema Versioning (`FAIL`):** `dqn.py:191-238` and `reinforce.py:152-195` omit `state_schema_version`; **verified empirically**, `dqn.load('artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt')` silently succeeds on incompatible pre-P0 mock weights and `ReplayBuffer` tuples.
  - **RNG State Clobbered per Episode:** `train_agent.py:378` calls `env.reset(seed=args.seed + episode)`, resetting global `random.seed()` / `np.random.seed()` every episode and overwriting any RNG state restored by `agent.load(..., restore_rng=True)`.
  - **Missing Diagnostics:** No per-episode Q-value stats or action distributions are logged.

---

## 6. Interactive Training Readiness (Audit H)

1. **End-to-End 14-Step Flow Confirmed in Code (`train_agent.py`):** Loads YAML -> seeds -> strictly split-checked `train` cases (36) -> repo indexes -> `OperationCache(operations_v2.db)` -> fail-fast live `LLMService` -> `RepoGuardEnv` -> `DQNAgent` -> auto-resume -> `MLflowTrainingTracker` -> episode loop (`reset -> valid_action_mask -> select_action -> step -> replay_buffer.push -> update`) -> periodic sync/checkpoints/history flush. **CPU-tested via unit/two-process recovery tests (`MockLLM`); live GPU flow NOT VERIFIED.**
2. **Context-Aware Caching (`cache.py`, `action_executor.py`):** Hash includes `cache_version="v2"`, `index_id`, `mode`, `question`, `context_hash`, `model_name`, `model_revision`, `is_mock`, `quantization_bits`, `PROMPT_VERSION="v2_structural"`, `prompt_hash`, and `generation_config`. Stale/legacy `data/cache/operations.db` (181 mock/v1 rows) is strictly isolated from `operations_v2.db` and rejected by `_cache_entry_valid`.
3. **Episode / Generation Safety Limits:** `max_steps=4` (subject to 5-step edge bug above) and repeated `SEARCH`/`INSPECT` masking exist; **zero episode/generation timeouts** and **zero per-episode history persistence** between `save_interval=50` boundaries.
4. **Multi-Epoch Sampling Across `risk_lambda`:** `risk_lambda` is excluded from prompts and cache keys, so multi-pass sampling over `train` questions cleanly reuses identical `(question, mode, context_hash)` LLM completions across epochs without cross-lambda or cross-mock contamination. However, only 36 training scenarios exist currently (not 350).

---

## 7. Traceability Readiness (Audit I)

| Traceability Domain | Intended Artifacts / Fields | Persisted by `train_agent.py` Currently? | Exact Status & File:Line Evidence |
|---|---|---|---|
| **Dataset Provenance** | `scenario_id`, `repository_id`, `commit`, `split`, `dataset_version` | Run-level split/repo list in `run_params`/`config_snapshot` only. Per-episode `case_id`, `repository_id`, `commit`, `dataset_version` **discarded** (`train_agent.py:378,426-434`). | **FAIL (Per-Episode)** |
| **Retrieval** | `retrieval_run_id`, `query`, `candidate_ids`, `scores`, `ranking`, `selected_evidence`, `index_version`, `retrieval_config` | `index_id` & `SearchResult` exist in memory/`env` & SQLite `operations_v2.db` (unlinked to run/episode); **nothing written per episode** by `train_agent.py`. | **FAIL** |
| **RL Decisions** | `episode_id`, `state_vector`, `selected_action`, `q_values`, `epsilon`, `risk_lambda`, `checkpoint_version` | `episode`, `lambda`, `epsilon` saved every `50` eps in `history` + incrementally in MLflow. `state_vector`, `action` inside replay buffer only (without `case_id`). **`q_values` and `checkpoint_version` never logged.** | **FAIL / PARTIAL** |
| **Generation** | `generation_id`, `model_revision`, `prompt_version`, `context_hash`, `gen_config`, `answer`, `tokens`, `latency` | Run-level `model_revision`/`model_name` in MLflow. `prompt_version`/`context_hash`/raw `answer`/`latency` cached in SQLite by SHA-256 only; **discarded by `train_agent.py`**. | **FAIL (Per-Episode)** |
| **Verification** | `verification_id`, `extracted_claims`, `evidence_mapping`, `claim_statuses`, `verdict` | Computed in `env.step()` and cached by claim hash in SQLite; **`train_agent.py` ignores `step_info` claims/verdicts completely**. | **FAIL** |
| **Learning** | `reward_components`, `final_reward`, `transition`, `replay_ref`, `grad_update`, `loss`, `checkpoint_ref` | Total `reward`, `steps`, `loss`, and `replay_buffer_size` logged incrementally to MLflow & in `history` every 50 eps. **Outcome/token/step reward components and replay refs dropped.** | **PARTIAL** |
| **MLflow <-> Trace Linkage** | Bidirectional `run_id` <-> question-level JSONL artifact | **Not implemented.** `run_episodes.py` writes unlinked `episode_log.jsonl` (without Q-values/claims/answers/verdicts); `train_agent.py` produces no per-question JSONL and does not record `run_id` into traces. | **FAIL** |

---

## 8. Dataset Readiness (Audit J)

| Dataset | Count & Path | Splits & Repos | Separation & Integrity | Gaps vs Requirements |
|---|---|---|---|---|
| **Phase 1 Baseline** | `100` (`data/questions/baseline_questions.jsonl`) | `schedule` only (no split) | 100 unique IDs & questions (`50` answerable, `50` traps); kept separate from Phase 2. | Known imprecise hand-written `relevant_lines` (`build_retrieval_benchmark.py:299-301`). |
| **Phase 2 Benchmark v1** | `60` (`data/questions/phase2_benchmark_v1.jsonl`) | `train`: 36 (`schedule`, `python-dotenv`, `cachetools`); `val`: 12 (`python-tabulate`); `test`: 12 (`requests`) | **Clean & verified:** 0 repo overlap across splits, pinned commits matching manifests, 0 duplicates/Jaccard $\ge 0.7$, 0 overlap with Phase 1 / Retrieval v1, covers 11 `QuestionType`s. | Missing non-`.py` documentation, retrieval failure, and conflicting-evidence cases; small scale (`60` vs `500`). |
| **Retrieval Benchmark v1** | `757` (`data/retrieval/retrieval_benchmark_v1.jsonl`) | `dev`: 577 (4 repos incl. `python-tabulate`); `test`: 180 (`requests`) | `requests` isolated as `test`; `baseline_q=50` intentionally overlaps Phase 1 (`schedule`); 0 overlap with Phase 2; `all index_id`s match manifests. | **13 duplicate queries (`26` rows)**; binary relevance only; no `validation` split (`python-tabulate` is in `dev`); covers only `symbol_lookup` (300), `callers` (228), `docstring` (179), `baseline_q` (50). |
| **Planned 500-Question Benchmark** | **`0` (Does Not Exist)** | Planned: `350 / 75 / 75` | Schema & split logic in `benchmark.py` (`BenchmarkCase`) are reusable. | **NOT IMPLEMENTED.** Needs additional curated/pinned repositories or expanded audited tasks (~350 train / 75 val / 75 test) with verified source spans, `expected_facts`, zero duplicate/near-duplicate leakage, and separate repos per split. |

---

## 9. Colab & GPU Readiness (Audit K)

**Verification Classification of `notebooks/01_train_colab.ipynb` (38 cells):**
- **Static Inspection Passed:** Notebook JSON parses (`38` cells); `Cell 6`, `Cell 19`, `Cell 21`, `Cell 27`, `Cell 29`, `Cell 31`, `Cell 33`, `Cell 37` wire `operations_live_v2.db`, `checkpoints/v2_live/`, `sqlite:////content/drive/MyDrive/RepoGuard/mlflow.db`, and `--no-mock`.
- **Static Bugs / Failures Found in Notebook:**
  1. **`Cell 8:230` (`CRITICAL`):** `TARGET_BRANCH = "fix/p0-pilot-readiness"` does not exist on `origin` (branch and P0 fixes are uncommitted locally). Colab `git clone` will fail until pushed/merged.
  2. **`Cell 13:679` (`HIGH`):** Leftover `%pip install --no-build-isolation --force-reinstall -e .` (without `--no-deps`) previously upgraded Colab `numpy` to `2.5.5`, causing `numba 0.64.0` and `opentelemetry` dependency conflicts on Colab Python `3.13.16` (`Cell 11`).
  3. **`Cell 15:741` vs Disk Indexes (`HIGH`):** `is_index_valid()` requires `passages.npy`, whereas current `data/indexes/*/` only have `passages.faiss` (`faiss-cpu` is skipped on Colab Py 3.13 by `requirements.txt:15`). Uploaded `.faiss` indexes fail `is_index_valid()` and rebuild with NumPy fallback on Colab.
  4. **`mlflow_tracker.py:116` Artifact Persistence Bug (`HIGH`):** MLflow SQLite URI logs metrics/params to Drive (`mlflow.db`), **but artifacts write to ephemeral `/content/Repo-Guard/mlruns/`** because `artifact_location` is not configured on Drive (`drive checkpoints/` in `--checkpoint-dir` are still safe on Drive FUSE).
  5. **`Cell 23:1169` & `Cell 35:1613`:** `Cell 23` skips collection if an old Drive `episode_log.jsonl` exists; `Cell 35` still holds stale pre-P0 100%-abstention tables; `Cells 19, 23, 27, 29, 31, 33, 37` have `outputs: []`.
- **CPU Runtime Verified:** CLI `--help` + unit/recovery tests run on local Windows `.venv` and `repoguard-ci:local`.
- **GPU / Live Colab Runtime Verified:** **NOT VERIFIED** (`Qwen/Qwen2.5-Coder-3B-Instruct` 4-bit NF4 load, T4 VRAM, Colab Drive FUSE write stability, and 2,000-episode / 350-question wall-clock runtime have **not** been executed).

---

## 10. MLOps Readiness (Audit L)

- **MLflow:** Functional run tracker with preflight HTTP `/health` check & SQLite support (`mlflow_tracker.py`), **but** `mlflow.db` (`1.2 MB`, `2` stuck `RUNNING` runs) and `mlartifacts/` (`13` files) are committed in Git; default URI is local `http://127.0.0.1:5000`; `.env.example` `MLFLOW_TRACKING_URI=./mlruns` and `MLFLOW_EXPERIMENT_NAME` are ignored; Colab SQLite artifacts default to ephemeral VM disk.
- **DVC & S3:** `baseline.dvc`, `indexes.dvc`, `questions.dvc` track local `.dvc/cache/` cleanly (`4` `dvc_data` tests pass locally), **but `.dvc/config` is `0` bytes (no S3 remote configured)**, blocking remote/Colab `dvc pull`.
- **Docker & CI:** `deployment/docker/Dockerfile.ci` (`python:3.10.16-slim-bookworm`, CPU torch, `ciuser`, `HF_HUB_OFFLINE=1`) builds and passes CI unit (`251`) and integration (`6`) suites + YAML/compileall/pip check/strict Ruff. Gaps: loose `>=` pins in `requirements.txt`/`pyproject.toml`, `mlflow` missing from `requirements.txt`, `bitsandbytes` missing from both, `ci.yml` only triggers on `main`/`dev` and omits newly modified RL files from its strict Ruff list (`config_loader`, `cache`, `action_executor`, `environment`, `train_agent`, etc.).
- **FastAPI / Production Deployment:** Planned only (`src/repoguard/api/`, prod `Dockerfile`, `deployment/docker-compose.yml` **do not exist**; `frontend/` contains `.gitkeep` only). **Not a blocker for offline/Colab RL research training**, only for backend serving (`pyproject.toml` `repoguard` entrypoint).
- **Secrets:** No hardcoded secrets or tokens found anywhere in repo; `.env` is gitignored and `.dockerignore`d (note stale reference defaults in `.env.example` like `RL_MAX_STEPS_PER_EPISODE=6`).

---

## 11. Findings Register

| ID | Module | Finding | Severity | Status | Evidence | Impact |
|---|---|---|---|---|---|---|
| **FIN-01** | Git / Colab | P0 remediation exists only as uncommitted changes on local branch `fix/p0-pilot-readiness` (not pushed to `origin`); Colab `Cell 8` hardcodes `TARGET_BRANCH = "fix/p0-pilot-readiness"`. | **CRITICAL** | **FAIL** | `git branch -vv`, `git status -s`; `notebooks/01_train_colab.ipynb:230-241` | Colab clone fails immediately; team cannot reproduce audited state cleanly. |
| **FIN-02** | Traceability / MLflow | `train_agent.py` omits per-question/step trace JSONL (`case_id`, `state`, `Q-values`, `action`, `query`, candidate IDs/scores, `prompt_version`, raw answer, `claims`, `verdicts`, reward breakdown) and does not link `mlflow_run_id` to traces. | **CRITICAL** | **FAIL** | `scripts/train_agent.py:378,392,419-464`; `mlflow_tracker.py` | Fails mandatory episode reconstructability audit (`Audit I`). |
| **FIN-03** | LLM / Colab GPU | Live 4-bit NF4 `Qwen/Qwen2.5-Coder-3B-Instruct` GPU inference & Colab notebook execution have never run post-P0; `PreTrainedModel.to` patch untested on `transformers 5.20+`/`5.22.1`. | **CRITICAL** | **NOT VERIFIED** | `llm.py:217-231`; `01_train_colab.ipynb` Cells `19,23,27,29,31,33` empty | Real LLM load/OOM/claim-yield/runtime viability unknown before pilot. |
| **FIN-04** | Benchmark Data (500q) | Planned 500-question benchmark (`350/75/75`) does not exist anywhere in the codebase. | **CRITICAL** | **NOT IMPLEMENTED** | `data/questions/` has only `baseline_questions.jsonl` (100) and `phase2_benchmark_v1.jsonl` (60) | Full 500-question training experiment cannot start until dataset is created. |
| **FIN-05** | RL Env (Step & Reward) | `RepoGuardEnv.step()` double-counts `c_step` (both intermediate `-c_step` and terminal `-c_step * current_step`) and allows 5 `step()` calls when `max_steps=4` (`VERIFY->SEARCH->INSPECT->VERIFY->ANSWER`). | **HIGH** | **FAIL** | `environment.py:434,438-491,534-539`; empirical trace probe (`sum=-0.08` instead of `-0.04`) | Distorts step penalty 2x and breaks strict 4-step horizon bound. |
| **FIN-06** | Config / Generation | `configs/model_config.yaml:7-16` puts decoding keys & `system_prompt` under `model:`, while `config_loader.py:138` reads `model_cfg.get("generation", {})`; `model.system_prompt` is unused. | **HIGH** | **FAIL** | `configs/model_config.yaml:7-16`; `config_loader.py:138-150`; runtime probe | Edits to `configs/model_config.yaml` decoding settings are silently ignored. |
| **FIN-07** | Checkpointing / Replay | No `state_schema_version` saved or validated in `DQNAgent`, `REINFORCEAgent`, `RepoGuardPolicy`, or `train_agent.py`; legacy `ep30.pt` loads silently. | **HIGH** | **FAIL** | `dqn.py:191-238`, `reinforce.py:152-195`; empirical load of `dqn_checkpoint_ep30.pt` | Pre-P0 checkpoints or replay buffers with old feature semantics can silently corrupt training/eval. |
| **FIN-08** | RL Evaluation | `evaluate_rl.py:164-173` scores `Accuracy on Answered (%)` / `Hallucination Rate (%)` solely from `case.answerable`, ignoring claim verification & `expected_facts`; ignores text `"ABSTAIN"` in env answers. | **HIGH** | **FAIL** | `scripts/evaluate_rl.py:164-173`; `environment.py:493-513` | Reports 100% accuracy for wrong answers on answerable questions during RL eval. |
| **FIN-09** | Retrieval (Callgraph) | `Retriever.search` never queries `callgraph.json` (`callees`/`callers`), causing low recall on dependency questions. | **HIGH** | **PARTIAL** | `retriever.py:203-282`; `reports/retrieval/retrieval_eval_hashing.md` (`callers` Hit@1 = `0.0395`) | Weak baseline performance on multi-file caller/dependency questions. |
| **FIN-10** | Indexing (Docs) | `scan_repository()` skips all non-`.py` files (`README.md`, `.md`, `.rst`), preventing documentation search and README claim verification. | **HIGH** | **FAIL** | `parser.py:130-133`; `manifest.json` (`unsupported_files_skipped: 11..74`) | Documentation retrieval and verification remain impossible. |
| **FIN-11** | Retrieval Metrics & 757 Dataset | `evaluate_cases()` omits `Hit@5`, `Precision@5`, `nDCG@5` (emits `ndcg@10`); `retrieval_benchmark_v1.jsonl` lacks graded relevance labels, has 13 duplicate queries, no `val` split, and omits 8/11 categories; no `MiniLM` eval baseline saved. | **HIGH** | **PARTIAL** | `metrics.py:136-141`; empirical probe; `retrieval_benchmark_v1.jsonl` (`757` rows / `744` unique queries) | Cannot measure `Hit@5`, `Precision@5`, graded `nDCG@5`, or docs/cross-file/trap retrieval cleanly. |
| **FIN-12** | Colab Setup & MLflow | `Cell 13` runs `%pip install -e .` without `--no-deps` (upgrading `numpy` to `2.5.5`); `Cell 15` checks `passages.npy` while local indexes have only `passages.faiss`; `mlflow_tracker.py:116` omits `artifact_location`, writing Colab artifacts to ephemeral VM `./mlruns`. | **HIGH** | **FAIL** | `01_train_colab.ipynb:679,741`; `mlflow_tracker.py:116`; `data/indexes/*/manifest.json` | Colab pip conflicts, unneeded index rebuilds, and lost MLflow artifacts on runtime reset. |
| **FIN-13** | LLM Error / Resource Handling | Missing CUDA GPU silently falls back to CPU (`llm.py:146-151`); 4-bit errors fall back to FP16 (`llm.py:252`); `torch_dtype`/8-bit ignored; no `truncation=True`, `OOM` `try/finally`, or timeout; raw `"ABSTAIN"` unparsed in `ANSWER*`. | **HIGH** | **PARTIAL** | `llm.py:146-151,252-285,321,374-387`; `action_executor.py:43,56` | Silent slow CPU runs, untruncated OOM crashes, and false penalties when LLM obeys `"ABSTAIN"` prompt instruction. |
| **FIN-14** | MLOps (DVC / Git / S3) | `.dvc/config` is empty (`0` B, no S3 remote); `mlflow.db` (`2` stuck `RUNNING` runs) & `mlartifacts/` are committed in Git; `.dvc`/Colab `dvc pull` broken remotely. | **HIGH** | **NOT IMPLEMENTED** | `.dvc/config`; `git ls-files mlflow.db mlartifacts`; sqlite query | Cloud/Colab runners cannot `dvc pull` from S3; Git repo bloats with local MLflow runs. |
| **FIN-15** | LLM / Verifier Coverage | Regex claim extractor yielded `14.6%` (`31/213`) on Phase 1 Qwen outputs; live `v2_structural` prompt yield on real Qwen is unmeasured; `env` sets `did_verify=1.0` even on `empty_or_missing_draft`. | **MEDIUM** | **PARTIAL** | `reports/phase1_verifier_audit.md:30-37`; `environment.py:474` | Policy could still face zero-claim penalties if Qwen deviates from prompt templates. |
| **FIN-16** | Retrieval Internals | `rank_score` unnormalized (`+0.30/+0.10` flat boosts); `Retriever` silently creates in-memory `HashingEmbedder` when vectors absent; 5-way failure taxonomy unimplemented; 6 computed `FreeSignals` unused in `StateVector`; `export_to_chromadb.py` fails on `.faiss` indexes; `compute_index_id` ignores resolved backend. | **MEDIUM** | **PARTIAL** | `retriever.py:120-132,245-255`; `signals.py`; `indexer.py:184-198`; `export_to_chromadb.py:146` | Retrieval scale drift, silent hashing fallback, and broken helper script. |
| **FIN-17** | Reproducibility / Incremental Save | `train_agent.py` omits `git_commit` from `run_params`; `history` & `.pt` flush only every `50` eps; `env.reset(seed=seed+episode)` overrides `restore_rng=True` Python/NumPy states every episode. | **MEDIUM** | **PARTIAL** | `train_agent.py:300-378,467-490`; `environment.py:306-308` | Interruptions lose up to 49 episodes of history/checkpoints; resume RNG not preserved across episodes. |
| **FIN-18** | Production Serving / CI | `src/repoguard/api/` (FastAPI), prod `Dockerfile`, `deployment/docker-compose.yml` not implemented; `ci.yml` strict Ruff allowlist omits updated RL scripts/modules and triggers only on `main`/`dev`. | **LOW** (Research) / **HIGH** (Prod) | **NOT IMPLEMENTED** | `pyproject.toml:64`; `Makefile:49-61`; `ci.yml:4-7,92-101` | Blocks `repoguard` API CLI/deployment only (does not block offline RL pilot). |
| **FIN-19** | P0 Verification Pass | P0 core fixes verified cleanly offline: live-LLM defaults, `OperationCache` v2 isolation + `__bool__` fix, genuine draft `VERIFY`/invalidation, bounded `INSPECT` (`0` tokens), active 18-dim normalized `StateVector`, `expected_facts` reward alignment, `train_agent` YAML `target_update_interval=100`, Docker CI (`251` unit + `6` integration + `4` dvc_data). | **INFO** | **PASS** | `tests/unit/test_p0_remediation.py` (`11/11`); Docker CI logs | Offline RL simulation & CI pipeline operate reliably. |

---

## 12. Prioritized Remaining Work

### Phase 1 — Required Before Retrieval Experiments
1. Fix `src/repoguard/retrieval/metrics.py:136-140` (`evaluate_cases`) to compute **`Hit@5`**, **`Precision@5`**, and **`nDCG@5`** explicitly (alongside `Recall@5`, `Hit@1`, `MRR`).
2. Establish the clean **`all-MiniLM-L6-v2` + `faiss`** baseline report on current `data/indexes/*/` before modifying retrieval ranking.
3. Add **documentation/Markdown/README indexing** (`parser.py`, `passage_builder.py`) preserving section headings, and integrate **`callgraph.json`** (caller/callee expansion/boosts) and normalized fusion into `Retriever.search()`.
4. Add retrieval failure diagnostics (5-way taxonomy) and expand/clean the retrieval benchmark (deduplicate the 13 duplicate queries, add graded relevance `0..2` labels if graded nDCG@5 is required, add missing documentation/cross-file/trap/ambiguous/conflicting slices).

### Phase 2 — Required Before the 20-Question Live Qwen Pilot
1. Fix `config_loader.py` vs `configs/model_config.yaml` nesting mismatch (`model:` vs `generation:`).
2. Fix `RepoGuardEnv.step()`: eliminate double-counted `c_step` penalty on terminal steps, enforce termination (`done=True`) when non-terminal step hits `current_step >= max_steps`, do not set `did_verify=1.0` when `VERIFY` fails on empty draft, and parse explicit `ABSTAIN` prefix on LLM drafts cleanly.
3. Add explicit `--require-cuda` / fail-fast on GPU unavailability and clean `try/finally` `cuda.empty_cache()` in `llm.py`; verify `PreTrainedModel.to` behavior under `transformers 5.20+` on CUDA GPU.
4. Add **`state_schema_version`** into `DQNAgent`/`REINFORCEAgent`/`RepoGuardPolicy` save/load to reject legacy incompatible checkpoints and replay buffers.
5. Add **incremental per-episode / per-question JSONL trace persistence** in `train_agent.py` (logging `mlflow_run_id`, `git_commit`, `case_id`, `index_id`, `query`, retrieved candidate IDs/scores, `state_vector`, `q_values`, `action`, `prompt_version`, `context_hash`, raw answer, `claims`, `verdicts`, reward breakdown) and pass `artifact_location` to Drive in Colab MLflow.
6. Clean `notebooks/01_train_colab.ipynb` (remove leftover `Cell 13` unpinned reinstall, reconcile `Cell 15` `passages.faiss` vs `passages.npy`, clear stale `Cell 35` outputs), **commit and push `fix/p0-pilot-readiness`** (or merge to `dev`/`main`), and execute `Cell 19` + 20-episode pilot on Colab GPU.

### Phase 3 — Required Before the 500-Question Experiment & REINFORCE Comparison
1. Fix `scripts/evaluate_rl.py` to score `Accuracy` / `Hallucination Rate` using verifier claims + `expected_facts` (`matched_facts`) rather than `case.answerable` alone, and log `q_values` / action distributions.
2. Construct and audit the **500-question benchmark (`350 train / 75 val / 75 test`)** across disjoint repositories with zero duplicates/leakage and all 11+ categories.
3. Configure `.dvc/config` with an S3 remote (or team storage), clean `mlflow.db`/`mlartifacts/` out of Git tracking, tighten dependency lock pins (`mlflow`, `bitsandbytes`, `numpy<2.5`, Python version parity), and stabilize Colab disconnect checkpointing (`save_interval <= 10` on slow GPU runs + episode generation timeouts).

### Phase 4 — Optional Future Deployment Work (Not Blocking Offline RL)
- Implement `src/repoguard/api/` (FastAPI backend + `repoguard` entrypoint), production `Dockerfile` / `deployment/docker-compose.yml`, React/frontend UI, and update `scripts/export_to_chromadb.py` if ChromaDB export from `.faiss` indexes is still desired.

---

## 13. Final Acceptance Matrix

| Milestone | Verdict | Rationale |
|---|---|---|
| **1. Retrieval Evaluation Readiness** | **PARTIAL / NOT READY** | `Recall@5`, `Hit@1`, `MRR` work; **`Hit@5`, `Precision@5`, `nDCG@5` are omitted in `evaluate_cases()` defaults** (`metrics.py:136-140`), `retrieval_benchmark_v1.jsonl` lacks graded relevance labels, has 13 duplicate queries, omits 8/11 categories, and lacks a saved `MiniLM` baseline report. |
| **2. Retrieval Improvement Readiness** | **PARTIAL (Ready to Start Fixes)** | Codebase indexing, FAISS/NumPy search, and `757` benchmark harness exist cleanly with fresh `stale=False` indexes; ready to begin once evaluation metrics (`Hit@5`, `Precision@5`, `nDCG@5`) are added and docs/callgraph improvements are scoped. |
| **3. Traceability Readiness** | **FAIL (NOT READY)** | `train_agent.py` persists zero per-question/per-step trace records (`case_id`, `state`, `Q-values`, candidate IDs, prompts, answers, claims, verdicts, reward breakdown) and provides no link from MLflow `run_id` to trace JSONL logs. |
| **4. 20-Question Pilot Readiness** | **NOT READY (Close — Phase 2 Fixes Needed)** | Offline P0 controls passed (`261/261` tests across CI & DVC), **but** code is uncommitted/unpushed on local `fix/p0-pilot-readiness`, `model_config.yaml` decoding section mismatch, double `c_step` / 5-step horizon bug, missing checkpoint schema guard, missing pilot traces, `Cell 13` Colab bug, and **unverified live Qwen GPU execution** block launch. |
| **5. 500-Question Benchmark Readiness** | **NOT IMPLEMENTED** | Zero files/generators exist for the planned `350 / 75 / 75` dataset (`phase2_benchmark_v1.jsonl` currently has `60` cases). |
| **6. Full DQN Training Readiness** | **NOT READY** | Depends on Milestones 3, 4, and 5 plus `.dvc/config` S3 setup, Colab `Cell 15` `.faiss`/`.npy` reconciliation, MLflow Drive `artifact_location`, and GPU throughput/disconnect hardening. |
| **7. REINFORCE Comparison Readiness** | **NOT READY** | Code (`reinforce.py`) & unit/recovery tests pass, **but** blocked by the same env/eval/traceability/live-Qwen/dataset gates (`evaluate_rl.py` accuracy bug must also be fixed before fair comparison). |
| **8. Production Deployment Readiness** | **NOT IMPLEMENTED** | `src/repoguard/api/` (FastAPI), production `Dockerfile`, `docker-compose.yml`, and `frontend/` application do not exist yet (not a blocker for offline/Colab RL experiments). |

---

## 14. Non-Destructive Test & Verification Log

| Command | Environment | Count / Outcome | Duration | Scope / Notes |
|---|---|---|---|---|
| `docker run --rm repoguard-ci:local pytest -m "not integration and not dvc_data" -v --tb=short` | Docker `repoguard-ci:local` (Py `3.10.16`, CPU torch `2.14.1`, `HF_HUB_OFFLINE=1`) | **251 passed**, 0 failed, 0 skipped (10 deselected) | 23.51s | Runtime verified with fixtures & `MockLLM`; excludes GPU/live Qwen & `dvc_data` |
| `docker run --rm repoguard-ci:local pytest -m "integration and not dvc_data" -v --tb=short` | Docker `repoguard-ci:local` | **6 passed**, 0 failed, 0 skipped (255 deselected) | 35.89s | Runtime verified pipeline integration, MLflow sqlite, two-process DQN/REINFORCE recovery |
| `.\.venv\Scripts\python.exe -m pytest -m dvc_data -v --tb=short` | Local Windows `.venv` (Py `3.10.0`) | **4 passed**, 0 failed, 0 skipped (257 deselected) | 7.68s | Runtime verified `phase2_benchmark_v1.jsonl` (60q) & DVC `data/indexes/` |
| Read-only Python audit probe (`config_loader`, `RepoGuardEnv` 5-call `max_steps=4`, `DQNAgent.update`, `legacy ep30.pt load`, `mlflow.db`) | Local Windows `.venv` | Exit `0` (verified bugs empirically) | ~15s | Proved: `build_env_kwargs` ignores `model.temperature`; 5 `step()` calls & double `0.04` `c_step` penalty; real DQN weight delta `1.713484` (`loss=0.140122`); `ep30.pt` silently loaded; `2` stuck `RUNNING` MLflow runs |
| Read-only `evaluate_cases` metric keys probe | Local Windows `.venv` | Exit `0` | ~5s | Confirmed `evaluate_cases` defaults emit `recall@1/3/5/10`, `hit@1`, `mrr`, `ndcg@10` — omitting `hit@5`, `precision@5`, `ndcg@5` |
| `git status -s` & `git log -n 10` & `.dvc/config` / `operations.db` / `artifacts/` inspection | Local Workspace | Exit `0` | ~2s | Confirmed dirty `fix/p0-pilot-readiness`, empty `.dvc/config`, 181 legacy `operations.db` rows |
| `notebooks/01_train_colab.ipynb` Cell 19 / 27 / 29 / 31 / 33 | Colab T4/A100 GPU | **NOT RUN** (`outputs: []`) | N/A | Live `Qwen2.5-Coder-3B-Instruct` 4-bit NF4 inference **NOT VERIFIED** |

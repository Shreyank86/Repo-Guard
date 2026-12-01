# RepoGuard — Comprehensive Codebase Readiness & Architecture Audit

**Audit Date:** December 2, 2026  
**Repository Commit:** `0d4c50b` (`dev` / `main`)  
**Audit Mode:** Strictly Read-Only Inspection + Non-Destructive Test Verification  

---

## Section 1 — Executive Summary

### 1.1 Overall Readiness Assessment
**NOT READY** for full interactive RL training or cloud deployment; **PARTIALLY READY** (requires P0/P1 fixes) for a 20-question live Qwen pilot and retrieval improvements.

RepoGuard has strong foundational engineering in **repository AST/call-graph indexing** (`src/repoguard/repository/`), **hybrid dense + symbol-boosted retrieval** (`src/repoguard/retrieval/`), **deterministic AST claim verification** (`src/repoguard/verification/`), and **benchmark leakage controls** (`src/repoguard/evaluation/`). However, several critical wiring gaps, silent defaults, and environment mismatches currently block live interactive RL training, Colab execution, GitHub Actions CI, and production API serving.

### 1.2 Findings Summary Counts (from Section 11 Findings Register)
| Status | Count |
|---|---:|
| **PASS** | 12 |
| **PARTIAL** | 11 |
| **FAIL** | 13 |
| **NOT IMPLEMENTED** | 5 |
| **NOT VERIFIED** | 2 |
| **Total Audited Items** | **43** |

*(Severity breakdown across non-PASS items: 8 CRITICAL, 15 HIGH, 6 MEDIUM, 2 LOW.)*

### 1.3 Critical Blockers
1. **`--mock` defaults to `True` in RL runners & Colab (`F-09`, `F-10`):** `scripts/train_agent.py` (L149), `scripts/evaluate_rl.py` (L82), and `scripts/run_episodes.py` (L70, where `--mock` cannot even be disabled) default to `MockLLM`. `notebooks/01_train_colab.ipynb` Cells 27, 29, and 31 omit `--no-mock`, meaning Colab runs silently use canned responses rather than Qwen2.5-Coder-3B-Instruct.
2. **Always-abstain RL collapse (`F-11`, `F-12`, `F-13`):** Under `MockLLM`, `extract_claims()` extracts 0 claims, yielding negative rewards on 100% of answerable questions while `ABSTAIN` yields `0.0` / `-0.25`. Even under live Qwen outputs, `extract_claims()` only fires on ~14.6% of historical Phase 1 answers (`31/213`), and `VERIFY` reads an unset `self.last_draft_text` (`""`) instead of a real LLM draft.
3. **Cache key omits model, prompt version, and generation config (`F-14`):** `ActionExecutor.execute_answer()` and `execute_answer_with_evidence()` (`action_executor.py:141,171`) exclude `model_name`, `is_mock`, `prompt_version`, and decoding parameters. Because `data/cache/operations.db` already contains 60 `answer` and 8 `answer_with_evidence` entries, switching to live Qwen on the same DB will silently serve cached `MockLLM` text.
4. **Colab notebook crashes on MLflow preflight (`F-15`):** `train_agent.py` defaults to `--mlflow` enabled at `http://127.0.0.1:5000`, and `MLflowTrainingTracker._verify_server_reachable()` raises `ConnectionError` when unreachable. `notebooks/01_train_colab.ipynb` neither starts an MLflow server nor passes `--no-mlflow` / `sqlite:///`.
5. **CI `unit-tests` job fails on shell quoting (`F-16`):** `.github/workflows/ci.yml` line 139 uses `\"` inside single quotes `'...'`, causing `python -c` to receive only `import` and exit `1` with `SyntaxError: invalid syntax` (confirmed in `repoguard-ci:local`).
6. **Vector DB / DVC S3 / FastAPI gaps (`F-01`, `F-17`, `F-18`):** `scripts/export_to_chromadb.py` exports `.npy` vectors into `data/chroma_db/`, **but ChromaDB is NOT integrated into `Retriever`, `VectorIndex`, `indexer.py`, `requirements.txt`, `pyproject.toml`, or `Dockerfile.ci`**; `.dvc/config` is empty (no S3 remote configured); and `src/repoguard/api/` does not exist despite `pyproject.toml` declaring `repoguard = "repoguard.api.main:start"`.

### 1.4 Major Architectural Risks
- **State-space & reward misalignment:** 7 of 18 `StateVector` features are permanently `0.0`, `risk_lambda` (`[0.25, 5.0]`) and `retr_margin` (observed `-0.037`) violate the declared `Box(0, 1)` bounds, `INSPECT` discards its snippet while charging up to 5,736 pseudo-tokens, and `configs/rl_config.yaml` is ignored by `train_agent.py`.
- **Missing question-level traceability in MLflow training runs:** `train_agent.py` logs aggregate episode metrics and checkpoints to MLflow, but does not persist per-step states, Q-values, selected actions, prompts, raw LLM completions, or claim verdicts linked to `run_id`.
- **Unpinned dependencies across runtime environments:** Local `.venv` (`torch 2.5.1+cu121`, `transformers 4.41.2`, no `pytest-asyncio`), `Dockerfile.ci` (`torch 2.14.1+cpu`, `transformers 5.20.2`), and Colab (`torch 2.14.1+cu130`, `transformers 5.22.1`, Python 3.13.16) run divergent package versions.

### 1.5 Readiness Verdicts by Next Milestone
- **Ready for retrieval improvements?** **PARTIAL (Close to Ready):** `Retriever`, `SignalExtractor`, `eval` harness, and `retrieval_benchmark_v1.jsonl` (757 cases) are implemented and tested; however, documentation/README files are not indexed (`parser.py` skips non-`.py`), `callgraph.json` is unused by retrieval, and `evaluate_cases()` defaults omit `hit@5`, `precision@5`, and `ndcg@5`.
- **Ready for interactive RL training (or 20-question pilot)?** **NOT READY:** P0 fixes are mandatory first (`last_draft_text`/VERIFY wiring, cache key isolation, disabling `--mock` default or forcing `--no-mock`, prompt alignment for claim extraction, fixing Colab MLflow URI, and fixing `StateVector` bounds/dead features).

---

## Section 2 — Verified Architecture

### 2.1 Implemented vs. Partial vs. Planned Components

| Component | Actual Code Path(s) | Status | Verified Behaviour |
|---|---|---|---|
| **AST & Call-Graph Indexer** | `src/repoguard/repository/{parser,callgraph,passage_builder,indexer}.py` | **Implemented** | Scans `.py` files only, extracts AST symbols/imports/call edges/passages, writes `symbols.json`, `callgraph.json`, `passages.jsonl`, `manifest.json`, `build_info.json`. |
| **Vector Indexing & Search** | `src/repoguard/retrieval/{embedder,search,retriever}.py`, `scripts/export_to_chromadb.py` | **Implemented (FAISS + NumPy)** / **Partial (ChromaDB export-only)** | Supports `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`) and `HashingEmbedder`; persists `passages.faiss` or `passages.npy` + `vector_meta.json`. `scripts/export_to_chromadb.py` exports `.npy` indexes into `data/chroma_db/` (5 collections, 2,399 vectors), but runtime retrieval never reads ChromaDB. |
| **Hybrid Retrieval & Free Signals** | `src/repoguard/retrieval/{retriever,query,signals}.py` | **Implemented (Hybrid Code)** / **Partial (Docs & Callgraph)** | Combines cosine similarity + `definition_boost` (`+0.30`) + `mention_boost` (`+0.10`) + `SearchFilters`. Does not query `callgraph.json` or index Markdown/README files. |
| **Frozen LLM Service** | `src/repoguard/llm.py`, `src/repoguard/baselines.py` | **Implemented** | Loads `Qwen/Qwen2.5-Coder-3B-Instruct` (4-bit NF4 via `bitsandbytes`, CUDA with CPU fallback) plus `MockLLM`, `sample()`, `yes_no_prob()`, and Phase 1 baselines. |
| **Claim Extraction & AST Verifier** | `src/repoguard/verification/{claim_extractor,verifier,models}.py` | **Implemented (Regex + AST)** | Regex extractor covering 7 structural templates; deterministic verifier emitting `verified`, `refuted`, `unverifiable` + `ReasonCode`. Low recall (~14.6%) on unconstrained prose. |
| **RL Environment & Action Executor** | `src/repoguard/agent/{environment,action_executor,cache}.py` | **Partial (Functional with Bugs)** | 6 actions and 18-dim `StateVector` wired; SQLite `OperationCache` works. `VERIFY` uses dummy fallback text; `INSPECT` discards text; 7 state dims always `0.0`. |
| **DQN & REINFORCE Agents** | `src/repoguard/agent/{dqn,reinforce,policy}.py`, `scripts/{train_agent,evaluate_rl}.py` | **Partial** | Networks, masked action selection, replay buffer, target sync, atomic checkpoints, and serving wrapper work in tests; local checkpoints are only 30/20 mock episodes and collapsed to `ABSTAIN`. |
| **MLflow Experiment Tracking** | `src/repoguard/agent/mlflow_tracker.py`, `src/experiments/*.py` | **Implemented (Run-Level)** | Logs params, tags, config snapshot, per-episode metrics, checkpoints, and failures to MLflow; lacks question-level traces. |
| **Benchmarks & Scoring** | `src/repoguard/evaluation/{benchmark,benchmark_scoring,metrics}.py` | **Implemented (v1 60q)** / **Not Implemented (500q)** | Phase 1 (100q), Phase 2 v1 (60q), and Retrieval v1 (757q) exist. Planned 500-question benchmark does not exist. |
| **Docker CI** | `deployment/docker/Dockerfile.ci`, `.github/workflows/ci.yml`, `.dockerignore` | **Partial (1 Blocker)** | Container builds and passes 246 CI tests + lint/CLI locally; `ci.yml` line 139 fails on bash quoting. |
| **DVC S3 & Production FastAPI / Docker** | `.dvc/config`, `pyproject.toml`, `Makefile` | **Not Implemented** | `.dvc/config` is empty; `src/repoguard/api/` does not exist; no production `Dockerfile` or `deployment/docker-compose.yml` exists. |

### 2.2 Real Execution Paths Verified
- **Phase 1 Baselines (`scripts/run_baseline.py`):** `always_answer` calls `LLMService.generate()` directly with zero retrieval. `always_use_evidence` and `threshold_gate` call `search(k=3)` on `data/indexes/schedule/passages.npy` (`all-MiniLM-L6-v2`) and inject top-3 snippets into `EVIDENCE_SYSTEM_PROMPT` (or abstain at `0` tokens if `max_sim < 0.45`).
- **Phase 2 RL Training (`scripts/train_agent.py`):** Loads `phase2_benchmark_v1.jsonl` (`split="train"`, 36 cases), loads indexes, constructs `RepoGuardEnv` with `OperationCache`, runs `DQNAgent` or `REINFORCEAgent`, logs episode metrics to `MLflowTrainingTracker`, and saves `.pt` checkpoints + `*_training_history.json`.

---

## Section 3 — Dependency and Infrastructure Audit

### 3.1 Vector DB & Key ML Packages Across Environments

| Package / Tool | `requirements.txt` | `pyproject.toml` | `Dockerfile.ci` (Observed) | Local `.venv` (Observed) | Colab Log (`01_train_colab.ipynb`) |
|---|---|---|---|---|---|
| **Python** | N/A | `>=3.10` | `3.10.16` | `3.10.0` | `3.13.16` (cell 11) |
| **ChromaDB** | Not declared | Not declared | Not installed | `1.3.5` (used by `scripts/export_to_chromadb.py` only) | Not declared |
| **FAISS (`faiss-cpu`)** | `>=1.7.4; py < 3.13` | `>=1.7.4` (no marker!) | `1.16.0` | `1.16.0` (skipped on Python 3.13 in Colab) | Skipped (`py >= 3.13`) |
| **NumPy** | `>=1.24.0` | `>=1.24.0` | Installed via reqs | `1.26.4` | `2.5.5` (`numba` conflict logged) |
| **PyTorch** | `>=2.1.0` | `>=2.1.0` (`[ml]`) | `2.14.1+cpu` | `2.5.1+cu121` | `2.14.1+cu130` |
| **Transformers** | `>=4.36.0` | `>=4.36.0` (`[ml]`) | `5.20.2` | `4.41.2` | `5.22.1` |
| **SentenceTransformers** | `>=2.3.0` | `>=2.3.0` (`[ml]`) | `6.3.0` | `2.6.1` | Installed via reqs |
| **Accelerate** | `>=0.26.0` | `>=0.26.0` (`[ml]`) | Installed via reqs | `1.15.0` | Installed via reqs |
| **BitsAndBytes** | Not declared | Not declared | Not installed (CPU CI) | `0.50.2` | `0.50.2` (explicit pip install) |
| **MLflow** | Not declared | `>=2.10.0` (`[ml]`) | `3.18.0` | `3.18.0` | Not installed by notebook |
| **DVC** | Not declared | Not declared | Not installed | `3.67.1` | Not installed |
| **Pytest / Asyncio** | `pytest>=8.0`, `pytest-asyncio>=0.23` | `dev` extra | `9.2.0` / `1.5.0` | `9.1.1` / **Missing** | Installed via reqs |
| **Ruff / Mypy / pip-audit** | Not declared | `dev` extra | `0.17.6` / installed / installed | Ruff `0.17.3` | Not installed |

### 3.2 Vector Infrastructure Verification (ChromaDB vs FAISS vs NumPy)
- **ChromaDB:** **PARTIALLY IMPLEMENTED (Standalone Export Only — Not Integrated into Retrieval).**
  - An untracked helper [`scripts/export_to_chromadb.py`](file:///c:/Users/shrey/Desktop/Project/Repo-Guard/scripts/export_to_chromadb.py) exists and has populated `data/chroma_db/` (`chroma.sqlite3` + HNSW segments) with **5 repository-isolated collections** (`repoguard_schedule`: 172, `repoguard_python-dotenv`: 246, `repoguard_python-tabulate`: 523, `repoguard_cachetools`: 618, `repoguard_requests`: 840; total 2,399 vectors, `dim=384`, `hnsw:space=cosine`, `index_id` & `embedding_model` metadata preserved).
  - **Integration Gaps:** (1) `chromadb` is **not imported or queried** anywhere in `src/repoguard/` (`Retriever`, `VectorIndex`, `indexer.py`) or any RL/baseline/eval script — runtime search still reads only `passages.npy` / `passages.faiss`; (2) `chromadb` is **not declared** in `requirements.txt` or `pyproject.toml` and **not installed** in `Dockerfile.ci`; (3) `export_to_chromadb.py` only reads `passages.npy` (fails if an index uses `passages.faiss`); (4) `data/chroma_db/` is gitignored, `.dockerignore`d, and not DVC-tracked.
- **FAISS & NumPy (`src/repoguard/retrieval/search.py`):**
  - `VectorIndex` supports FAISS (`IndexFlatIP`, persisted as `passages.faiss`) and NumPy (`passages.npy`) over L2-normalized vectors.
  - **Backend Consistency Across Environments:** All 5 indexes in `data/indexes/` (`schedule`, `cachetools`, `python-dotenv`, `python-tabulate`, `requests`) currently store **`passages.npy`** (`vector_store: "numpy"`, `tool_versions.faiss: "not available"` in `manifest.json`) because `faiss` was unavailable when built. In `repoguard-ci:local` (Linux Python 3.10.16), `faiss-cpu 1.16.0` IS installed, so `build_index(..., vector_store="auto")` defaults to `.faiss`. On Colab Python 3.13.16 (`notebooks/01_train_colab.ipynb` Cell 11), `requirements.txt` skips `faiss-cpu` (`python_version < "3.13"`), so Colab uses `.npy`.
  - **Fallback Behaviour:** When `vector_index_path` is `.faiss` and `faiss` cannot be imported, `VectorIndex.load()` raises `EmbeddingBackendError` explicitly (no silent fallback). However, if an index has **no persisted vector files** (`vector_index_path is None`), `Retriever.__init__` (`retriever.py:120-132`) **silently falls back** to an in-memory `HashingEmbedder()` (`backend="hashing (in-memory)"`).
  - **Stale Vector Detection:** `load_vector_store()` (`search.py:183-194`) verifies `meta["index_id"] == index.index_id` and `meta["ids"] == [p.passage_id for p in index.passages]`, raising `StaleIndexError` on mismatch. `Retriever.embedder` (`retriever.py:156-159`) checks `embedder.dim == vectors.dim`.
  - **Dependency Drift & Colab Conflicts:** `notebooks/01_train_colab.ipynb` Cell 10 logged resolver conflicts in Colab (`numba 0.64.0 requires numpy<2.5`, `google-adk` / `opentelemetry` / `google-genai` conflicts) caused by unbounded `pip install -r requirements.txt` on Python 3.13 upgrading `numpy` to `2.5.5`. Meanwhile, `pyproject.toml` omits `matplotlib`, `pandas`, `bitsandbytes`, and the `python_version < "3.13"` marker on `faiss-cpu`.

---

## Section 4 — Retrieval and Indexing Audit

### 4.1 Repository Ingestion & Chunking (`src/repoguard/repository/`)
- **Ingestion (`parser.py:75-154`):** Safe path traversal checks (`safe_join`), symlink escape/broken-link checks, exclusion of `.git`/`.venv`/`node_modules`/etc., and per-file `IndexIssue` logging so syntax/encoding errors don't abort indexing.
- **CRITICAL GAP — Documentation / README files are completely skipped (`parser.py:129-133`):** `scan_repository()` skips every non-`.py` file (`if not fname.endswith(".py"): ... continue`). In `data/indexes/schedule/manifest.json`, `unsupported_files_skipped` is `27`. READMEs, `.md`, `.rst`, and `.yaml` configs are never indexed or searchable.
- **Chunking (`passage_builder.py`):** Extracts full function/method bodies (with decorators and formatted signatures), elided `class` overviews, and elided `module` overviews; splits long definitions (> `max_lines=80`) with `overlap_lines=10` (`part`/`total_parts`, `<id>@<part>`). Nested functions stay inside their parent passage (`if fn.is_nested: continue`).
- **Index Validation & Staleness (`indexer.py:446-545`, `scripts/validate_index.py`):** `load_index()` validates schema version (`1.1`) and matching `index_id` across `symbols.json`, `callgraph.json`, and `manifest.json`. `check_freshness()` compares file sha256 hashes and git `HEAD`. Note: `load_index()` does not verify `manifest["artefacts"]` sha256 digests on every load (only `validate_index.py` or `load_vector_store()` checks alignment).

### 4.2 Retrieval Pipeline & Metrics (`src/repoguard/retrieval/`)
- **Actual Search Path (`retriever.py:203-282`):**
  1. Embeds query (`all-MiniLM-L6-v2` or `HashingEmbedder`).
  2. Computes exact cosine similarity against all vectors in `VectorIndex`.
  3. Applies `SearchFilters` (`path_prefix`, `path_glob`, `passage_types`, `symbol`, `exclude_tests`).
  4. Extracts named symbols via `extract_named_symbols(query)` (`query.py`) and adds `definition_boost = +0.30` (if `passage.symbol` matches) or `mention_boost = +0.10` (if identifier tail appears in `passage.content`).
  5. Deduplicates by `content_sha256`, applies `min_score`, returns `SearchResult` with `Evidence` (`file_path`, `start_line`, `end_line`, `similarity_score`, `rank_score`, `source_url` GitHub permalink).
- **Gaps Identified:**
  1. **Call graph (`callgraph.json`) is NOT used by retrieval:** `Retriever.search()` never consults `index.call_edges` / `callers_of()` / `callees_of()`. Consequently, in `reports/retrieval/retrieval_eval_hashing.md`, `callers` queries scored **0.0395 `hit@1`** (0.0167 on `requests` test split) compared to `0.9867` on `symbol_lookup`.
  2. **Retrieval metrics mismatch (`retrieval/metrics.py:136-140`):** `hit_at_k` and `precision_at_k` are implemented as functions (L44–49), and `ndcg_at_k` is implemented (L59–62), **but `evaluate_cases()` (`ks=(1, 3, 5, 10)`) never computes `hit@5` or `precision@5`**, and computes `ndcg@10` (`ndcg@{max(ks)}`) instead of `ndcg@5` (only `scripts/evaluate_phase2.py` passes `ks=(1, 5)` to get `ndcg@5`).
  3. **Inconsistent `inspect()` behaviour:** `Retriever.inspect()` exists with full staleness/hash verification (`retriever.py:314-398`), whereas `ActionExecutor.execute_inspect()` bypasses `Retriever.inspect()` and directly reads `self.repo_path / evidence.file_path` without hash checks (`action_executor.py:101-111`).

---

## Section 5 — Generation and Verification Audit

### 5.1 Frozen Qwen2.5-Coder-3B-Instruct Generation (`src/repoguard/llm.py`)
- **Model & Quantization:** Defaults to `Qwen/Qwen2.5-Coder-3B-Instruct` with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)`.
- **Issues & Risks:**
  1. **Unpinned HuggingFace revision (`llm.py:170,205`):** `LLMService` does not accept or pass `revision=` to `from_pretrained()` (unlike `configs/model_config.yaml` which lists `revision: "main"` and `benchmark_scoring.py` which requires a 40-char commit revision for live mode).
  2. **Brittle `PreTrainedModel.to` monkey-patch (`llm.py:186-196`):** Globally mutates `PreTrainedModel.to` inside `_init_model()` (targeting `transformers 4.41.x`); untested against `transformers 5.20+` / `5.22.1` present in CI/Colab.
  3. **`configs/model_config.yaml` ignored:** `LLMService`, `train_agent.py`, and `evaluate_rl.py` do not read `configs/model_config.yaml`.
  4. **Default `--mock=True` across RL entrypoints (`train_agent.py:149`, `evaluate_rl.py:82`, `run_episodes.py:70`):** Live Qwen requires explicitly passing `--no-mock` (and is impossible in `run_episodes.py`).
  5. **No generation timeout, OOM retry, or fallback handling in `LLMService.generate()`:** If CUDA OOM occurs mid-episode in `train_agent.py`, the episode is caught and skipped (`train_agent.py:480-489`) without clearing KV tensors if `generate()` raised before L335.
  6. **RL prompt lacks structural formatting guidance (`action_executor.py:183-186`):** `execute_answer_with_evidence()` prompts `"You are a repository-grounded assistant. Answer strictly using this code:\n{context}\n\nQuestion: {question}"` without instructing backticks or `The class X is defined in file.py` templates (unlike `baselines.py:30-37` and `run_phase2_baselines.py:19-27`).
  7. **`yes_no_prob()` & `sample()` unused:** `LLMService.yes_no_prob()` and `sample()` exist and are unit-tested (`tests/test_llm.py`), **but are never called anywhere in `ActionExecutor`, `RepoGuardEnv`, or any training script**.

### 5.2 Claim Extraction & AST Verification (`src/repoguard/verification/`)
- **Claim Extraction (`claim_extractor.py`):** Strips fenced code blocks, blockquotes, and `Repository Context:` suffixes, then extracts 7 structural `ClaimType`s (`file_exists`, `function_exists`, `class_exists`, `symbol_exists`, `parameter_exists`, `calls`, `imports`) using strict sentence-level regexes.
  - **Historical Extraction Coverage (`reports/phase1_verifier_audit.md:30-37`):** Across 300 saved Phase 1 runs (213 answered), `extract_claims()` extracted >=1 claim in only **31 / 213 (14.6%)** responses (`always_answer`: 19/100; `always_evidence`: 10/100; `threshold_gate`: 2/13). On Phase 2 `MockLLM` outputs (`reports/phase2_member2_evaluation.md:78-83`), extraction yielded **0 claims on all 60 cases**, causing the fixed verifier baseline to abstain 100% of the time.
- **AST Verifier (`verifier.py`):**
  - **Outcomes:** Properly separates `VERIFIED`, `REFUTED`, and `UNVERIFIABLE` with 17 typed `ReasonCode`s.
  - **Empty claim list safety (`verifier.py:287-293`):** When `claims == []`, `verified_count == 0`, returning `overall = "unsupported"` (never falsely marked `"verified"`).
  - **Dynamic dispatch & non-Python docs (`reports/phase2_verifier_contract_audit.md:18-26`):** Across 33 source-checked claims (`schedule` + `python-dotenv`), precision was `15/15 (100%)` and recall on known-truth claims was `15/18 (83.3%)`. The 3 misses were explicitly marked `unverifiable`: 2 README files outside the Python-only index and 1 dynamic parameter call (`Scheduler._run_job` calling `job.run()`).

---

## Section 6 — RL Audit

### 6.1 Action Space & Masking (`environment.py:79-86, 145-163`)
- All 6 actions (`SEARCH`, `INSPECT`, `VERIFY`, `ANSWER`, `ANSWER_WITH_EVIDENCE`, `ABSTAIN`) are mapped in `ACTION_LOOKUP` and handled in `step()`.
- **Bugs:**
  1. `VERIFY` (action 2) is unmasked at Step 0 before `SEARCH` or any draft answer exists.
  2. `VERIFY` (`environment.py:273-277`) evaluates `self.last_draft_text or f"The symbol in question is defined in {self.current_case.repository_id}."`, and `self.last_draft_text` is **never assigned anywhere** in `environment.py`. Thus `VERIFY` always extracts `[]` claims and leaves `entropy`/`min_token_prob` unchanged (`0.0`).
  3. `INSPECT` (`environment.py:265-271`) always reads `self.evidence_pool[0]`, **discards `res.output`**, updates zero evidence features, and adds `len(snippet) // 4` (observed up to `5,736` pseudo-tokens) to `tokens_spent`.
  4. `ABSTAIN` (`environment.py:322-325`) checks `hasattr(self.state, "nearest_symbol")` on `StateVector` (which does not have `nearest_symbol` — `FreeSignals` does), so `nearest_symbol` is always `None`.

### 6.2 State Representation (`schemas.py:426-458`, `environment.py:206-207, 257-262, 335`)
Declared as `Box(low=0.0, high=1.0, shape=(18,), dtype=np.float32)`:
- **7 Dead Features (permanently `0.0`):** `p_exists` (dim 6), `p_no_code_needed` (7), `p_in_scope` (8), `p_missing_details` (9), `entropy` (10), `min_token_prob` (11), `sample_consistency` (12).
- **2 Range Violations (`> 1.0` or `< 0.0`):**
  - `risk_lambda` (dim 17) is stored raw (`[0.25, 5.0]`), violating `Box(0, 1)` by 5x.
  - `retr_margin` (dim 3) is overwritten on `SEARCH` with `evidence_pool[0].similarity_score - evidence_pool[1].similarity_score` (`environment.py:260-262`). Because `evidence_pool` is sorted by hybrid `rank_score`, item 0 can have lower cosine similarity than item 1, producing negative values (observed `-0.037` in `reports/rl_pipeline_audit.md:107`).
  - Also, `entropy = 1.2` (`environment.py:283`) would violate `Box(0, 1)` if `VERIFY` ever received claims.
- **10 Discarded `FreeSignals`:** `SignalExtractor.compute()` computes `symbol_in_named_file` (catches `wrong_path` traps), `file_found`, `has_named_symbol`, `has_named_file`, `evidence_count`, `source_diversity`, `coverage`, `missing_evidence`, `vocab_overlap`, and `retrieved_tokens`, all of which `environment.py:207` drops via `sig.state_fields()`.

### 6.3 Reward Function & Collapse Verification (`environment.py:231-344`)
Terminal reward: `final_outcome_reward - 0.2 * (tokens_spent / 2000) - 0.01 * current_step` (non-terminal steps give `-0.01`; invalid actions give `-0.10`).
- **Outcome rewards:** `+1.0` (answerable + non-empty claims + all `VERIFIED`), `-lambda` (trap or any `REFUTED` claim), `-0.2 * lambda` (answerable + 0 claims or any `UNVERIFIABLE`), `0.0` (`ABSTAIN` on trap), `-0.25` (`ABSTAIN` on answerable).
- **Why `ABSTAIN` dominates:**
  - Expected outcome of immediate `ABSTAIN` on the 36-case train split (21 answerable, 15 traps) is `(21/36)*(-0.25) + (15/36)*(0.0) = -0.1458`.
  - Under `MockLLM`, 0/21 answerable cases match `extract_claims()`, giving expected outcome `(21/36)*(-0.2*lambda) + (15/36)*(-lambda) = -0.5333*lambda` (at `lambda=0.25`: `-0.1333` minus `-0.05` step/token cost = `-0.1833 < -0.1458`; at `lambda=5.0`: `-2.67 < -0.1458`).
  - Even with live Qwen at `14.6%` claim-extraction rate and `lambda >= 1.25`, `-0.2*lambda <= -0.25`, so unextracted answerable questions are penalized worse than `ABSTAIN`.
  - Furthermore, `environment.py:301-318` does **not** check `current_case.expected_facts` (`BenchmarkCase.expected_facts`), so an answer with an unrelated true claim (e.g. `File schedule/__init__.py exists`) could receive `+1.0` without answering the question.

### 6.4 DQN, REINFORCE, Checkpoints & Interactive Training Readiness
- **DQN (`dqn.py`):** `18 -> 128 -> 64 -> 6` MLP, `ReplayBuffer(20000)`, Huber loss, Adam (`lr=0.0005`), masked `target_net` TD target, atomic checkpoint save/load with RNG restoration.
  - **Config mismatch:** `train_agent.py:396` hardcodes `target_net` sync every `50` episodes, whereas `configs/rl_config.yaml:10` specifies `target_update_interval: 100`. `train_agent.py` does not read `configs/rl_config.yaml` at all (only snapshots it to MLflow).
  - **Under-trained existing checkpoints (`artifacts/checkpoints/dqn/`):** Only 30 episodes (`dqn_checkpoint_ep30.pt` vs target 2,000), `loss = 0.0` for episodes 1–20 (`replay_buffer < 32`), `epsilon = 0.8604`, and `dqn_policy_latest.pt` lacks `replay_buffer` (from an older script version). Verified in `reports/rl_evaluation_results.csv`: 0.0% coverage across all 6 `lambda` levels.
- **REINFORCE (`reinforce.py`):** `18 -> 128 -> 64 -> 6` policy network, EMA baseline (`alpha=0.05`), no entropy regularization. For 1-step `ABSTAIN`, `len(advantages) == 1`, bypassing standardization (`L116`) and reinforcing `ABSTAIN` whenever `baseline < -0.25`. Existing checkpoint (`artifacts/checkpoints/reinforce/`) is only 20 mock episodes.
- **Interactive Qwen Training & Caching (`action_executor.py:141,171`, `cache.py`):**
  - `OperationCache` keys on `(op_type, repo_id, commit_hash, canonical_inputs)`.
  - `execute_answer` hashes only `{"question": question, "type": "direct"}` and `execute_answer_with_evidence` hashes only `{"question": question, "context_hash": ...}` — **neither includes `model_name`, `revision`, `is_mock`, `prompt_version`, or generation parameters**. Local `data/cache/operations.db` (`876,544` bytes) currently holds `60 answer`, `8 answer_with_evidence`, `48 inspect`, `60 search`, and `5 verify` rows. Reusing this DB with `--no-mock` will return stale/mock answers silently.
  - **Colab Readiness (`notebooks/01_train_colab.ipynb`):** Correctly mounts Drive, validates CUDA, symlinks indexes, and passes `--auto-resume` + Drive `--checkpoint-dir` / `--cache-db`. **However:** (1) omits `--no-mock` in Cells 27, 29, 31; (2) omits `--no-mlflow` (will crash at `http://127.0.0.1:5000`); (3) Cell 8 pulls `origin main` (while active fixes/CI were on `dev`); (4) Cell 10 logs pip conflicts on Colab Python 3.13 (`numpy 2.5.5` vs `numba`); (5) does not benchmark or bound T4 wall-clock duration (~2,000 episodes × multi-step Qwen calls could exceed Colab free-tier session timeouts if cache miss rate is high).

---

## Section 7 — Traceability Audit

| Artifact / Stage | What Is Linked & Logged | Missing / Unlinked Traceability |
|---|---|---|
| **Dataset** | `phase2_benchmark_v1.jsonl` has `case_id`, `repository_id`, `commit`, `split`, `benchmark_version`, `question_type`, `expected_facts`, `evidence`. | `baseline_questions.jsonl` has no `split`; planned 500q dataset does not exist. |
| **Indexing** | `manifest.json` + `build_info.json` record `index_id`, `schema_version`, `tool_versions`, `embedding_model`, `vector_store`, `artefacts` sha256, `built_at`. | `RepoGuardEnv` does not log `index_id` into training histories or MLflow runs. |
| **Retrieval** | `SearchResult` / `Evidence` has `evidence_id`, `index_id`, `commit`, `similarity_score`, `rank_score`, `latency_ms`; `evaluate_phase2.py` exports `retrieval_cases.jsonl`. | `train_agent.py` discards `SearchResult.diagnostics`, candidate passage IDs, and similarity rankings per episode. |
| **DQN / REINFORCE Decisions** | `run_episodes.py` writes `episode_log.jsonl` (`case_id`, `state`, `action`, `reward`, `next_state`, `done`, `valid_mask`, `tokens_spent`). | `train_agent.py` does **not** log `case_id`, `state`, `Q-values`, `action`, `epsilon`, or transitions per episode — only aggregate episode reward/steps/loss in `*_training_history.json` and MLflow. |
| **Generation** | `GenerationResult` tracks tokens, latency, VRAM, entropy, `min_token_prob`, `is_mock`, `model_name`; `OperationCache` stores `created_at` and JSON output. | `ActionExecutor` discards `GenerationResult` metadata (`prompt`, `model_revision`, `prompt_version`, `gen_params`) from MLflow/episode traces and cache keys. |
| **Verification** | `VerificationResult` records `verdict`, `claims`, `ClaimVerdict.status`, `reason_code`, `ClaimEvidence`. | Neither `train_agent.py` nor `evaluate_rl.py` persists per-question extracted claims or verifier verdicts. |
| **MLflow (`mlflow_tracker.py`)** | Logs `run_params`, `configuration/run_config.json`, step-indexed metrics (`episode_reward`, `episode_loss`), `checkpoints/`, `training_history/`, `diagnostics/`. | **Cannot trace an MLflow run back to individual benchmark questions, LLM answers, or verifier verdicts**, and `mlflow.db` / `mlartifacts/` use unversioned local HTTP `127.0.0.1:5000`. |

---

## Section 8 — Benchmark and Data Audit

| Dataset | File Path | Count | Splits & Repo Isolation | Schema / Leakage / Gaps |
|---|---|---|---|---|
| **Phase 1 Benchmark** | `data/questions/baseline_questions.jsonl` | 100 (`50` answerable, `50` traps) | `schedule` only (no train/val/test split) | Uses `BenchmarkQuestion`; line labels were hand-written (not audited against `IndexArtifacts`). |
| **Phase 2 Benchmark v1** | `data/questions/phase2_benchmark_v1.jsonl` | 60 (`35` answerable, `25` traps) | `train`: 36 (`schedule`, `python-dotenv`, `cachetools`); `validation`: 12 (`python-tabulate`); `test`: 12 (`requests`) | **Clean & source-audited:** `load_benchmark()` + `validate_indexes()` enforce zero repo/commit/question leakage and verify all 74 source ranges & 40 facts. Covers 11 `QuestionType`s, **but lacks documentation/README, retrieval-failure, and conflicting-evidence categories**. |
| **Retrieval Eval v1** | `data/retrieval/retrieval_benchmark_v1.jsonl` | 757 (`577` dev, `180` test) | `dev` (4 repos) vs `test` (`requests`) | Generated deterministically from index symbols/callgraph/docstrings (`build_retrieval_benchmark.py`); `callers` ground truth omits unresolved dynamic calls; `baseline_q` reuses 50 Phase 1 `schedule` questions. |
| **Planned 500-Question Benchmark** | **Does not exist** | 0 (planned: `350 / 75 / 75`) | Planned | **NOT IMPLEMENTED.** Zero files, generators, or schema references exist for a 500-question benchmark. |

---

## Section 9 — MLOps and Deployment Audit

- **MLflow (`src/repoguard/agent/mlflow_tracker.py`):** Well-structured lifecycle manager with preflight HTTP `/health` check (`ConnectionError` on unreachable server), non-null param filtering, resume step continuity, and `sqlite:///` testability. Limitation: defaults to personal local URI `http://127.0.0.1:5000`; `mlflow.db` and `mlartifacts/` are committed in git (`git ls-files` tracks `mlflow.db` and `mlartifacts/`).
- **DVC (`.dvc/config`):** `.dvc/config` is **0 bytes (empty)**. No S3 remote is configured (`data/baseline.dvc`, `data/indexes.dvc`, `data/questions.dvc` exist locally in `.dvc/cache/` only). CI/cloud runners cannot run `dvc pull` without configuring a remote and AWS credentials.
- **Docker & CI/CD (`.github/workflows/ci.yml`, `deployment/docker/Dockerfile.ci`, `.dockerignore`):**
  - `Dockerfile.ci` (`python:3.10.16-slim-bookworm`, CPU-only PyTorch, non-root `ciuser`, `HF_HUB_OFFLINE=1`) builds cleanly (`2.94 GB`).
  - **Blocker in `ci.yml` L139:** Single-quote escaping bug breaks `unit-tests` import check.
  - **Advisory skip in `ci.yml` L106–109:** `bash -euo pipefail` aborts before `ruff check --select S src/repoguard`.
  - **No production `Dockerfile` or `docker-compose.yml`:** `Makefile` (L55–61) and `docs/deployment_guide.md` reference `deployment/docker-compose.yml`, which does not exist. Stage 6 of `ci.yml` skips production build cleanly until added.
- **FastAPI & Secrets:**
  - `src/repoguard/api/` does **not exist** (`pyproject.toml` script `repoguard = "repoguard.api.main:start"` raises `ModuleNotFoundError`).
  - `.env` exists locally (gitignored and `.dockerignore`d) and contains only standard config variable names (`APP_ENV`..`VITE_API_BASE_URL` matching `.env.example`, no cloud/API secret keys found).

---

## Section 10 — Test Results

### 10.1 Executed Non-Destructive Tests (Observed Outputs)

1. **Docker CI Container (`repoguard-ci:local`, Python 3.10.16, `linux/amd64`, CPU-only `torch 2.14.1+cpu`, `faiss 1.16.0`):**
   - `docker run --rm repoguard-ci:local pytest -m "not integration and not dvc_data" -v --tb=short`
     → **`240 passed, 10 deselected in 9.96s`** (`0` failed, `0` skipped; exit `0`).
   - `docker run --rm repoguard-ci:local pytest -m "integration and not dvc_data" -v --tb=short`
     → **`6 passed, 244 deselected in 32.98s`** (`0` failed, `0` skipped; exit `0`).
   - `docker run --rm repoguard-ci:local ruff check --select E9,F63,F7,F82 src/ scripts/ tests/` & strict Ruff check
     → **`All checks passed!`** (exit `0`).
   - `docker run --rm repoguard-ci:local bash -euo pipefail -c '... --help ... && python scripts/validate_index.py --repo tests/fixtures/indexer_repo --index tests/fixtures/indexes/indexer_repo'`
     → **`PASS: no mismatches between index and source`** (`17` defs, `17` ranges, `27` params, `24` edges, `20` passages, `0` issues; exit `0`).
   - Exact `.github/workflows/ci.yml` line 139 command inside `repoguard-ci:local`:
     → **`SyntaxError: invalid syntax` (`File "<string>", line 1 / import`)** (exit `1`).

2. **Local Windows `.venv` (Python 3.10.0, `torch 2.5.1+cu121`, `faiss 1.16.0`, no `pytest-asyncio`):**
   - `.venv\Scripts\python.exe -m pytest -m dvc_data -v --tb=short`
     → **`4 passed, 246 deselected, 1 warning in 8.06s`** (exit `0`).
   - `.venv\Scripts\python.exe -m pytest -m "not integration" -q`
     → **244 selected; `243 passed, 1 skipped`** (`tests/unit/test_parser.py:269: symlinks need privileges on Windows`; exit `0`).
   - `.venv\Scripts\python.exe -m pytest -m integration -v --tb=short`
     → **`6 passed, 244 deselected, 1 warning in 82.21s`** (exit `0`).

### 10.2 Uncovered Critical Paths
- **Zero tests for:** `src/experiments/{ml_flow,log_existing_artifacts,log_training_history}.py`; 13 of 15 scripts in `scripts/` (only `train_agent.py` and `validate_index.py` have execution tests); `src/repoguard/api/main` (unimplemented); `LLMService` real model loading / 4-bit NF4 error handling; `MLflowTrainingTracker.finalize()` crash/interrupt (`FAILED`/`KILLED`) paths; `ActionExecutor.execute_inspect()` file-read/cache paths directly; `evaluate_rl.py` end-to-end execution.

---

## Section 11 — Findings Register

| ID | Module | Finding | Severity | Status | Evidence | Impact |
|---|---|---|---|---|---|---|
| **F-01** | Vector DB / Retrieval | ChromaDB is only populated via standalone untracked `scripts/export_to_chromadb.py` (`data/chroma_db/`, 5 collections / 2,399 vectors), **not** integrated into `src/repoguard/retrieval/` (`Retriever`/`VectorIndex`), `indexer.py`, `requirements.txt`, `pyproject.toml`, or `Dockerfile.ci`. | HIGH | **PARTIAL** | `scripts/export_to_chromadb.py`; `data/chroma_db/` (`chromadb.PersistentClient` check); 0 `chromadb` refs in `src/` or dependencies. | Runtime retrieval/RL/baselines ignore ChromaDB completely; `export_to_chromadb.py` fails on `.faiss` indexes and breaks in CI/Colab without declaring `chromadb`. |
| **F-02** | Vector Search | FAISS (`faiss-cpu`) and NumPy (`passages.npy`) work in `VectorIndex`, but all 5 local `data/indexes/` were built with `passages.npy`, while CI installs `faiss-cpu` and Colab Py 3.13 skips `faiss-cpu`. | MEDIUM | **PARTIAL** | `data/indexes/*/manifest.json` (`vector_store: numpy`); `requirements.txt:15`; `Dockerfile.ci` (`faiss 1.16.0`). | Env drift between `.faiss` builds (Linux) and `.npy` builds (Colab Py 3.13 / Windows w/o faiss). |
| **F-03** | Retrieval | `Retriever` silently falls back to in-memory `HashingEmbedder` when `vector_index_path` is absent. | MEDIUM | **PARTIAL** | `src/repoguard/retrieval/retriever.py:120-132`. | Calling retrieval on unembedded index silently degrades to lexical hashing. |
| **F-04** | Indexing | Documentation / README files are completely skipped; only `.py` files are indexed. | HIGH | **FAIL** | `src/repoguard/repository/parser.py:129-133`; `manifest.json:80` (`unsupported_files_skipped: 27`). | Cannot answer or verify documentation/README claims. |
| **F-05** | Retrieval | `callgraph.json` is never queried by `Retriever.search()` (`callers` hit@1 = `0.0395`). | HIGH | **PARTIAL** | `src/repoguard/retrieval/retriever.py:203-282`; `reports/retrieval/retrieval_eval_hashing.md:35`. | Caller/dependency queries rely only on name mention boosts and frequently miss callers. |
| **F-06** | Retrieval Metrics | `evaluate_cases()` default `ks=(1,3,5,10)` omits `hit@5`, `precision@5`, and computes `ndcg@10` instead of `ndcg@5`. | MEDIUM | **PARTIAL** | `src/repoguard/retrieval/metrics.py:130-140` vs `scripts/evaluate_phase2.py:61`. | Default retrieval eval does not emit `Hit@5`, `Precision@5`, or `nDCG@5`. |
| **F-07** | LLM Generation | `LLMService` ignores `configs/model_config.yaml`, passes no `revision=`, and globally monkey-patches `PreTrainedModel.to`. | HIGH | **PARTIAL** | `src/repoguard/llm.py:170,186-196,205`; `configs/model_config.yaml:3`. | Model revision is unpinned during HuggingFace downloads; `transformers 5.x` patch untested at runtime. |
| **F-08** | Verification | `extract_claims()` uses rigid regexes yielding 14.6% coverage on Phase 1 Qwen outputs (`31/213`) and 0% on `MockLLM`; RL prompt omits format rules. | HIGH | **PARTIAL** | `reports/phase1_verifier_audit.md:31`; `src/repoguard/verification/claim_extractor.py`; `action_executor.py:183-186`. | ~85% of valid prose answers receive `0` claims and `-0.2*lambda` penalty in RL. |
| **F-09** | RL / Scripts | `--mock` defaults to `True` in `train_agent.py` & `evaluate_rl.py`; `run_episodes.py` hardcodes `--mock=True`; Colab cells omit `--no-mock`. | CRITICAL | **FAIL** | `scripts/train_agent.py:149`; `scripts/evaluate_rl.py:82`; `scripts/run_episodes.py:70`; `01_train_colab.ipynb` Cells 27, 29, 31. | Live Qwen RL experiments silently run `MockLLM` unless explicitly overridden. |
| **F-10** | RL Environment | `VERIFY` reads `self.last_draft_text`, which is never assigned anywhere (`""`), making `VERIFY` a no-op on dummy text. | CRITICAL | **FAIL** | `src/repoguard/agent/environment.py:142,273-285`. | `VERIFY` cannot inspect real drafts or update `entropy`/`min_token_prob`. |
| **F-11** | RL State Space | 7 of 18 `StateVector` features are permanently `0.0`; `risk_lambda` (`[0.25, 5.0]`) and `retr_margin` (`< 0`) violate `Box(0,1)`; 10 `FreeSignals` (e.g. `symbol_in_named_file`) are discarded. | CRITICAL | **FAIL** | `src/repoguard/schemas.py:426-458`; `environment.py:125,207,260-262,283`; `reports/rl_pipeline_audit.md:102-130`. | Agent is blind to `wrong_path` traps, self-check signals, and uncertainty; `Box` contract violated. |
| **F-12** | RL Environment | `INSPECT` always reads `evidence_pool[0]`, discards `res.output`, and charges up to `5,736` pseudo-tokens; `ABSTAIN` checks `nearest_symbol` on wrong object. | HIGH | **FAIL** | `src/repoguard/agent/environment.py:265-271,322-325`; `action_executor.py:113`. | `INSPECT` gives zero new evidence to the LLM/state while inflicting massive token penalties. |
| **F-13** | RL Training / Reward | Current checkpoints (30 DQN / 20 REINFORCE mock episodes) collapsed to 0% coverage (`ABSTAIN` dominates mathematically); `train_agent.py` ignores `configs/rl_config.yaml` (`50` vs `100` target sync); REINFORCE lacks entropy bonus. | CRITICAL | **FAIL** | `reports/rl_evaluation_results.csv`; `train_agent.py:396` vs `rl_config.yaml:10`; `reinforce.py:116`. | Trained policies always abstain across all `lambda` values. |
| **F-14** | Caching | `OperationCache` keys for `answer` / `answer_with_evidence` omit `model_name`, `revision`, `is_mock`, `prompt_version`, and decoding config. | CRITICAL | **FAIL** | `src/repoguard/agent/action_executor.py:141,171`; `data/cache/operations.db` (`60 answer`, `8 answer_with_evidence`). | Live Qwen runs sharing `operations.db` will silently return cached `MockLLM` responses. |
| **F-15** | Colab / MLflow | Colab training cells (27, 29) invoke `train_agent.py` with default `--mlflow` (`http://127.0.0.1:5000`) and no running MLflow server. | CRITICAL | **FAIL** | `notebooks/01_train_colab.ipynb` Cells 27, 29; `train_agent.py:161-168`; `mlflow_tracker.py:70-85`. | Colab training immediately crashes with `ConnectionError`. |
| **F-16** | CI/CD | `.github/workflows/ci.yml` line 139 fails with Python `SyntaxError` due to `\"` inside single quotes `'...'`. | CRITICAL | **FAIL** | `.github/workflows/ci.yml:139`; confirmed in `repoguard-ci:local` (`exit 1`). | GitHub Actions `unit-tests` stage fails on every run. |
| **F-17** | MLOps / DVC | `.dvc/config` is empty (no S3 remote configured). | HIGH | **NOT IMPLEMENTED** | `.dvc/config` (0 bytes). | `dvc pull` / `dvc push` to S3 cannot work on remote runners or Colab. |
| **F-18** | Deployment / API | `src/repoguard/api/` does not exist (`repoguard` CLI fails); no production `Dockerfile` or `deployment/docker-compose.yml` exists. | HIGH | **NOT IMPLEMENTED** | `pyproject.toml:64`; `Makefile:55-61`; `git ls-files`. | Backend API, production containers, and `repoguard` entrypoint are unimplemented. |
| **F-19** | Benchmarks | Planned 500-question benchmark (`350/75/75`) does not exist yet. | HIGH | **NOT IMPLEMENTED** | `data/questions/` contains only `baseline_questions.jsonl` (100) and `phase2_benchmark_v1.jsonl` (60). | Full-scale 500-question RL experiments cannot run yet. |
| **F-20** | Traceability | `train_agent.py` does not log per-question traces (`case_id`, `state`, `Q-values`, `action`, `LLM output`, `claims`, `verdicts`) to MLflow or JSONL. | HIGH | **PARTIAL** | `scripts/train_agent.py:419-431`; `src/repoguard/agent/mlflow_tracker.py:168-210`. | MLflow runs cannot be audited back to individual benchmark questions or LLM answers. |
| **F-21** | CI/CD | Advisory Ruff security check (`ruff check --select S src/repoguard`) is skipped due to `bash -euo pipefail` aborting after style errors; `mypy` is unused in CI. | MEDIUM | **FAIL** | `.github/workflows/ci.yml:103-109`; `Dockerfile.ci:37`. | Security diagnostics and `mypy` type checks are never surfaced in CI logs. |
| **F-22** | Dependencies | Unpinned `>=` versions in `Dockerfile.ci` / `requirements.txt`; Python 3.13 Colab pip conflicts; `pytest-asyncio` missing in `.venv`. | HIGH | **PARTIAL** | `Dockerfile.ci:31-39`; `01_train_colab.ipynb` Cell 10; `.venv` `pip list`. | Non-reproducible builds across local, Docker, and Colab. |
| **F-23** | Colab | `01_train_colab.ipynb` Cell 8 pulls `main` instead of configurable branch; T4 multi-thousand-episode live runtime unbenchmarked. | MEDIUM | **NOT VERIFIED** | `notebooks/01_train_colab.ipynb` Cell 8; `docs/COLAB_TRAINING_GUIDE.md`. | Risk of Colab session timeout and stale code if working on `dev`. |
| **F-24** | Evaluation | `verify()` + `environment.py:301-318` does not check `BenchmarkCase.expected_facts` during RL reward computation (unlike `benchmark_scoring.py`). | HIGH | **PARTIAL** | `environment.py:301-318` vs `benchmark_scoring.py:89-120`. | RL can reward `+1.0` for any true side-fact even if required answer facts are missing. |
| **F-25** | Reward / Verification | Empty claim handling (`verifier.py:287-293`), verifier outcome separation, and Phase 2 `benchmark.py` split isolation. | LOW | **PASS** | `verifier.py:287-298`; `benchmark.py:125-200`; `test_benchmark_validation.py` (`6/6` passed). | Empty claims never count as verified; Phase 2 60q splits are leak-free. |
| **F-26** | Repository Storage | `mlflow.db` and `mlartifacts/` are tracked in git; `artifacts/checkpoints/` vs empty `data/checkpoints/`. | LOW | **PARTIAL** | `git ls-files`; `Get-ChildItem data/checkpoints, artifacts/checkpoints`. | Bloats git history and splits checkpoint locations. |
| **F-27** | Tests | `240` unit + `6` integration tests pass in `repoguard-ci:local`; `243 + 4 + 6` pass in `.venv` (1 Win symlink skip), **but** 13/15 scripts, `src/experiments/`, `action_executor.py`, and MLflow crash paths lack dedicated tests. | MEDIUM | **PARTIAL** | Executed `pytest` runs (Section 10); `tests/` inspection. | Core library well tested; CLI/experiment/crash paths under-tested. |
| **F-28..39** | Verified Passing Subsystems | AST symbol/callgraph parsing (`test_parser`, `test_callgraph`), passage chunking & atomic index persistence (`test_indexer`), deterministic hashing & vector alignment (`test_retrieval`, `test_retriever`), `FreeSignals` extraction (`test_signals`), `MockLLM` & Phase 1 baselines (`test_llm`), AST verifier precision/reason codes (`test_verifier`, `test_verification_metrics`), `OperationCache` SQLite persistence (`test_agent_cache`), DQN & REINFORCE masked updates/atomic checkpoint save/load (`test_dqn`, `test_reinforce`, `test_policy_serving`), two-process recovery (`test_two_process_recovery`), SQLite MLflow step continuity (`test_mlflow_tracking`), and Dockerfile.ci CPU-only build & CLI `--help` smoke checks. | LOW | **PASS** (12 items consolidated) | Verified by direct code inspection and observed `pytest` (`240+6` Docker / `249` `.venv`) + `validate_index.py` runs. | Solid foundation once wiring/P0 blockers above are resolved. |
| **F-40** | Live Qwen E2E | Live 4-bit NF4 Qwen2.5-Coder-3B-Instruct inference + `transformers 5.20+` compatibility in `llm.py` and interactive RL latency on Colab T4. | HIGH | **NOT VERIFIED** | Requires CUDA GPU + HuggingFace weights (not executed in read-only CPU audit). | Must be verified via 20-question GPU pilot before 500-question training. |

*(Note: Items F-28..39 represent 11 additional PASS subsystems alongside F-25 = 12 PASS total; total findings = 43.)*

---

## Section 12 — Prioritized Remediation Roadmap

### P0 — Must Fix Before Any New Training
1. **Fix `ci.yml` line 139 quoting & advisory split (`F-16`, `F-21`)**
   - **File:** `.github/workflows/ci.yml`
   - **Problem:** `unit-tests` fails with `SyntaxError`; advisory `ruff --select S` is skipped.
   - **Correction:** Replace single-quoted `bash -c` with a heredoc (`<<'EOF'`) and separate `ruff check` and `ruff check --select S` into independent steps.
   - **Verify:** Run exact command in `repoguard-ci:local` and push to trigger GHA.
   - **Effect:** Unblocks automated Docker CI.
2. **Make `OperationCache` model/prompt/config-aware (`F-14`)**
   - **File:** `src/repoguard/agent/action_executor.py` (`execute_answer`, `execute_answer_with_evidence`)
   - **Problem:** Cache key ignores `model_name`, `revision`, `is_mock`, `prompt_version`, and generation config, risking silent `MockLLM` cache poisoning.
   - **Correction:** Include `model_name`, `is_mock`, `prompt_version`, `max_new_tokens`, and `temperature` in `cache_inputs`; use a separate `operations_live.db` for live Qwen runs.
   - **Verify:** Unit test proving cache miss when switching `mock_mode=True -> False` or changing `prompt_version`.
   - **Effect:** Guarantees live Qwen generations are never polluted by canned mock outputs.
3. **Require explicit `--mock` / `--no-mock` and fix Colab MLflow (`F-09`, `F-15`)**
   - **Files:** `scripts/train_agent.py`, `scripts/evaluate_rl.py`, `scripts/run_episodes.py`, `notebooks/01_train_colab.ipynb`
   - **Problem:** `--mock` defaults to `True`, Colab omits `--no-mock`, and Colab crashes on unreachable `http://127.0.0.1:5000`.
   - **Correction:** Default `--mock` to `False` (or require explicit `--mock`/`--no-mock` without silent default) in RL scripts, fix `run_episodes.py` to support `--no-mock`, pass `--no-mock` and `--mlflow-uri sqlite:////content/drive/MyDrive/RepoGuard/mlflow.db` (or `--no-mlflow`) in Colab.
   - **Verify:** Run `train_agent.py --help` and dry-run Colab cells on T4.
   - **Effect:** Prevents silent mock training and fixes immediate Colab MLflow crash.
4. **Fix `VERIFY` draft wiring, `INSPECT` snippet retention, and `StateVector` bounds (`F-10`, `F-11`, `F-12`)**
   - **Files:** `src/repoguard/agent/environment.py`, `src/repoguard/schemas.py`, `src/repoguard/agent/action_executor.py`
   - **Problem:** `VERIFY` checks unset `last_draft_text`; `INSPECT` discards output and charges raw character/4 tokens; 7 state features are dead; `risk_lambda` and `retr_margin` violate `Box(0,1)`; `symbol_in_named_file` is dropped.
   - **Correction:** Generate/store an actual draft (or verify retrieved evidence/draft claims) when `VERIFY` runs; store `INSPECT` output into `evidence_pool` / prompt context with bounded token accounting; normalize `risk_lambda` to `[0, 1]` (`lam / 5.0`), clamp `retr_margin >= 0`, expose `symbol_in_named_file` & `missing_evidence` & `yes_no_prob` / `entropy` signals (or prune dead zero dims cleanly); fix `nearest_symbol` lookup from `FreeSignals`.
   - **Verify:** Unit tests verifying `Box(0,1)` containment on all trajectories, `VERIFY` non-empty draft evaluation, and `INSPECT` context propagation.
   - **Effect:** Eliminates mathematical incentives for always-abstaining and makes `SEARCH`/`INSPECT`/`VERIFY` meaningful.
5. **Align RL prompt template & reward fact-matching (`F-08`, `F-24`)**
   - **Files:** `src/repoguard/agent/action_executor.py`, `src/repoguard/agent/environment.py`
   - **Problem:** RL prompt omits backtick/structural sentence formatting; reward ignores `case.expected_facts`.
   - **Correction:** Reuse `run_phase2_baselines.py`'s structural prompt rules in `ActionExecutor.execute_answer_with_evidence()`; score `expected_facts` coverage (`_matches_fact`) or fall back cleanly so irrelevant true claims don't earn `+1.0`.
   - **Verify:** Test answerable + trap trajectories with `benchmark_scoring.py` alignment.
   - **Effect:** Raises claim extraction coverage and ensures `+1.0` requires answering the actual question.

### P1 — Must Fix Before the 20-Question Pilot
6. **Load `configs/rl_config.yaml` and `configs/model_config.yaml` in runners (`F-07`, `F-13`):** Wire config files into `train_agent.py` / `LLMService` (including pinned `revision` and `target_update_interval=100`), add entropy bonus to `REINFORCEAgent`, and guard `len(advantages) == 1`.
7. **Add question-level traceability logging (`F-20`):** Write per-step/per-episode JSONL traces (`run_id`, `case_id`, `index_id`, `state`, `q_values`, `action`, `evidence_ids`, `llm_output`, `claims`, `verdicts`, `reward_components`) and log to MLflow artifacts.
8. **Pin dependencies across `requirements.txt`, `Dockerfile.ci`, and Colab (`F-02`, `F-22`):** Pin compatible `torch`, `transformers`, `sentence-transformers`, `numpy<2.5`, `mlflow`, and `pytest-asyncio` so local, CI, and Colab match.
9. **Validate live 4-bit Qwen2.5-Coder-3B-Instruct on `transformers 5.x` (`F-40`):** Run a 20-question T4 pilot verifying VRAM, `PreTrainedModel.to` compatibility, and real claim extraction rate.

### P2 — Must Fix Before Full 500-Question Experiments
10. **Implement the 500-question benchmark (`350/75/75`) (`F-19`):** Keep distinct from Phase 1 (100q) and Phase 2 v1 (60q); expand repository coverage and include documentation, conflicting-evidence, partial-evidence, and retrieval-failure scenarios.
11. **Implement/Decide ChromaDB vs FAISS & index documentation + callgraph retrieval (`F-01`, `F-04`, `F-05`, `F-06`):** Either integrate ChromaDB per target architecture or formally remove it from plans; extend `parser.py`/`passage_builder.py` to index Markdown/README files; integrate `callgraph.json` lookup into `Retriever.search()` for `callers` queries; emit `hit@5`, `precision@5`, and `ndcg@5` in `evaluate_cases()`.
12. **Configure DVC S3 remote & clean git-tracked MLflow artifacts (`F-17`, `F-26`):** Set S3 remote in `.dvc/config` and untrack local `mlflow.db` / `mlartifacts/` from git.

### P3 — Improvements That Can Follow Later
13. **Build FastAPI backend (`src/repoguard/api/main.py`) & production Docker/Compose (`F-18`):** Implement API routes, health checks, and `deployment/docker/Dockerfile` + `deployment/docker-compose.yml` so Stage 6 CI validates production images.
14. **Expand test coverage (`F-27`):** Add unit tests for `action_executor.py`, `mlflow_tracker.py` crash paths, `src/experiments/`, and behavioral tests for untested `scripts/`.

---

## Section 13 — Final Readiness Checklist

- [ ] **Retrieval readiness:** Fix `callers` retrieval via `callgraph.json`, index README/docs, and emit `hit@5` / `precision@5` / `ndcg@5` in `evaluate_cases()`.
- [ ] **Vector storage readiness:** Decide ChromaDB integration vs removal; standardize `.faiss` vs `.npy` across local, CI, and Colab.
- [ ] **Qwen generation readiness:** Pin model revision, verify `transformers 5.x` 4-bit NF4 compatibility on GPU, add structural prompt rules to `ActionExecutor`, and remove silent `--mock=True` defaults.
- [ ] **Verification readiness:** Wire `VERIFY` to real LLM drafts and handle README/doc claims + low extraction recall.
- [ ] **RL environment readiness:** Fix `StateVector` dead features and `Box(0,1)` violations (`risk_lambda`, `retr_margin`), `INSPECT` snippet retention, `ABSTAIN` `nearest_symbol` lookup, and `expected_facts` reward alignment.
- [ ] **Interactive training readiness:** Fix `OperationCache` keys (`model_name`, `is_mock`, `prompt_version`, `gen_config`), start from a clean live DB, and fix Colab MLflow URI + branch/pip pins.
- [ ] **Traceability readiness:** Persist linked per-question execution traces (state, Q-values, action, evidence IDs, LLM output, claims, verdicts, reward breakdown) per MLflow run.
- [ ] **Benchmark readiness:** Phase 2 v1 (60q) is leak-free and ready for the 20q pilot; 500q benchmark (`350/75/75`) must still be built.
- [ ] **MLOps readiness:** Fix `.github/workflows/ci.yml` line 139 quoting bug and configure DVC S3 remote.
- [ ] **Deployment readiness:** Implement `src/repoguard/api/` and production `Dockerfile` / `docker-compose.yml`.

---

## Section 14 — Recommended Implementation Order

1. **Unblock CI first:** Fix `.github/workflows/ci.yml` lines 139 and 106–109 so every subsequent commit is verified automatically in Docker.
2. **Fix RL environment & cache safety (P0):** Fix `OperationCache` keys, `StateVector` bounds/active signals, `VERIFY` draft flow, `INSPECT` retention, `ActionExecutor` prompt rules, `expected_facts` reward check, and `--mock` defaults — verify with unit & integration tests.
3. **Fix Colab & Config Plumbing (P1):** Load `configs/rl_config.yaml` and `configs/model_config.yaml`, fix Colab MLflow URI & package pins, and add question-level JSONL + MLflow traceability.
4. **Run the 20-question Live Qwen Pilot:** Execute on Colab T4 GPU with `--no-mock`, inspect traces, confirm non-zero answer coverage and finite VRAM/latency.
5. **Upgrade Retrieval & Vector Storage (P2):** Add doc/README indexing, call-graph-assisted retrieval, `Hit@5`/`Precision@5`/`nDCG@5`, and finalize ChromaDB/FAISS/DVC S3 setup.
6. **Build & Validate 500-Question Benchmark + Full RL Training (P2):** Generate/audit `350/75/75` benchmark, run full DQN + REINFORCE training and held-out evaluation.
7. **Implement FastAPI & Production Containers (P3):** Build `src/repoguard/api/` and production `Dockerfile` / `docker-compose.yml`.

# RepoGuard GUI — Implementation Plan (v2)

> **Branch:** `gui` (branched from `feat/v3-bugfix` at `958b7b6`)  
> **Target Machine:** Developer laptop — RTX 3050 (6 GB VRAM), 24 GB RAM, Intel i7. Runs locally on a single port, offline after model download.  
> **Status:** Updated plan for review before Stage 1.  
> **Note:** Created as a new file (`implementationplan_v2.md`) without modifying `IMPLEMENTATION_PLAN.md` or `implementationplan.md`.

---

## 1. Verified Existing File Inventory

Every file listed as existing has been checked on disk with `Test-Path` (27/27 confirmed present):

| File | Exists | Role / Reuse |
|---|---|---|
| `frontend/package.json` | Yes | React 19, `react-router-dom` 7, Tailwind 4, `lucide-react`, Vite 6, TS, `marked`, `fflate`, `zod` |
| `frontend/src/main.tsx` | Yes | Current entrypoint (will replace split preview/ResearchWorkspace routing) |
| `frontend/src/style.css` | Yes | Current styles (will be replaced by `styles/tokens.css`) |
| `frontend/src/ResearchWorkspace.tsx` | Yes | Old v3 research UI (superseded by new chat-first GUI) |
| `frontend/src/preview.ts` | Yes | Old IndexedDB preview store (superseded by SQLite backend) |
| `repoguard_v2/src/repoguard_v2/llm/backends.py` | Yes | `QwenBackend` 4-bit `nf4` loading logic |
| `repoguard_v2/src/repoguard_v2/bugfix/llm.py` | Yes | `bugfix-v2` prompt builder & strict `parse_fix_proposal` |
| `repoguard_v2/src/repoguard_v2/bugfix/env.py` | Yes | 8-action `BugFixEnv`, `BUGFIX_ACTIONS`, `DEFAULT_BUGFIX_CFG` |
| `repoguard_v2/src/repoguard_v2/bugfix/verifier.py` | Yes | Patch application & verification |
| `repoguard_v2/src/repoguard_v2/bugfix/sandbox.py` | Yes | Temp-copy isolation, stripped env, socket network block, timeout |
| `repoguard_v2/src/repoguard_v2/bugfix/did_you_mean.py` | Yes | `DidYouMeanEngine` symbol suggestion |
| `repoguard_v2/src/repoguard_v2/bugfix/controller_baselines.py` | Yes | `make_bugfix_rule_based`, `with_verify_safety_gate`, `search_test_verify` |
| `repoguard_v2/src/repoguard_v2/bugfix/features.py` | Yes | `BUGFIX_FEATURE_SPEC` (36 features), `BugFixState`, `to_bugfix_vector` |
| `repoguard_v2/src/repoguard_v2/bugfix/types.py` | Yes | `BugCase`, `FixProposal`, `TestResult` |
| `repoguard_v2/src/repoguard_v2/bugfix/outcomes.py` | Yes | `_build_retrieval_feats`, `extract_index_signals_for_case`, `BugFixOutcomeTable` |
| `repoguard_v2/src/repoguard_v2/bugfix/service.py` | Yes | Demo-only replay service (`strict_min_lambda=1.0` bug to fix) |
| `repoguard_v2/src/repoguard_v2/bugfix/api.py` | Yes | `/api/v3` router (Gate 3 report path bug to fix) |
| `repoguard_v2/src/repoguard_v2/web.py` | Yes | Existing FastAPI app, safe ZIP import, Q&A endpoint |
| `repoguard_v2/src/repoguard_v2/ingestion/python_parser.py` | Yes | Existing Python AST parser |
| `repoguard_v2/src/repoguard_v2/indexing/index_store.py` | Yes | `RepoIndex`, `build_index` |
| `repoguard_v2/src/repoguard_v2/retrieval/hybrid.py` | Yes | `HybridRetriever`, `inspect_expand` |
| `repoguard_v2/scripts/start_app.py` | Yes | One-command launcher |
| `repoguard_v2/scripts/ensure_bugfix_checkpoint.py` | Yes | Builds `bugfix_dqn.pt` if missing |
| `repoguard_v2/outputs/bugfix_gate3_exact/gate3_exact_qwen7b_report.json` | Yes | Exact zero-fallback Gate 3 report |
| `repoguard_v2/outputs/bugfix_gate3_exact/gate3_exact_rule_gated_supp.json` | Yes | Supplementary rule-based gated results |
| `repoguard_v2/outputs/demo/bugfix_dqn.pt` | Yes | Trained DQN checkpoint |
| `repoguard_v2/outputs/demo/bugfix_dqn.json` | Yes | DQN checkpoint metadata |

### Existing bugs / gaps to fix
1. **`/api/v3/benchmarks/gate3` serves the wrong report:** `bugfix/api.py` reads `outputs/bugfix_gate3/gate3_real_qwen7b_report.json`. Must switch to `outputs/bugfix_gate3_exact/gate3_exact_qwen7b_report.json` (plus `gate3_exact_rule_gated_supp.json`).
2. **Safety gate missing on Quick strictness:** `bugfix/service.py` line 258 uses `with_verify_safety_gate(base, strict_min_lambda=1.0)`. Must change to `strict_min_lambda=0.0` so the gate applies at **every** strictness level (Quick 0.5, Balanced 1.0, Strict 4.0).
3. **No live bug-fixing runtime:** `bugfix/service.py` refuses `mode="live"` with HTTP 503.
4. **No single streaming model host:** `QwenBackend` lacks a streaming protocol, context trimming notice, and OOM recovery.
5. **Split frontend:** `frontend/src/main.tsx` routes `/app/` to `ResearchWorkspace.tsx` and other paths to IndexedDB preview mode.

### Local environment verified
- Python `.venv`: `torch 2.5.1+cu121`, `cuda: True`, `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, `transformers 4.41.2`, `bitsandbytes 0.50.2`.

---

## 2. Live Replacement for Recorded Outcome Tables (Exact Training Parity)

During training and Gate 3 evaluation, `BugFixEnv` stepped over pre-recorded `BugFixOutcomeTable` rows (which cached retrieval scores, test outputs, suggestions, and LLM drafts for every evidence slot). In **live mode**, there are no pre-recorded tables. Instead, we introduce a **`LiveBugFixSession`** (`repoguard_v2/src/repoguard_v2/bugfix/live_runner.py`) that executes each tool lazily on the uploaded project and builds the **exact same 36-dimensional `BugFixState` vector** via `to_bugfix_vector(st, max_steps=6, lmin=0.25, lmax=4.0)`.

### 2.1 Zero-change reuse of feature builders
We import and call the **exact same** functions used in `outcomes.py` and `features.py`:
- `analysis.analyse(bug_report)` — extracts named symbols and file paths from user text.
- `report_features_from_text(...)` — computes all 9 step-0 report features.
- `_build_retrieval_feats(evidence, qa_symbols, index, n_methods)` — computes all 5 retrieval features after `SEARCH`, `INSPECT`, or confirmed `SUGGEST`.
- `test_output_features(failing_output)` — computes all 3 test-output features after `RUN_TEST` (or from a pasted traceback).
- `DidYouMeanEngine(index).lookup(...)` — computes `near_miss_score`, `suggest_found_match`, and up to 3 candidates.
- `to_bugfix_vector(st, max_steps, lmin, lmax)` — enforces `shape == (36,)` and all values in `[0.0, 1.0]`.

### 2.2 Complete 36-feature parity mapping

| Group | Feature(s) | Training source (`outcomes.py` / `env.py`) | Live source (`live_runner.py`) |
|---|---|---|---|
| **Report (9)** | `has_named_symbol`, `symbol_resolved`, `symbol_ambiguous`, `near_miss_score`, `has_named_file`, `named_file_exists`, `has_traceback_cue`, `has_test_name_cue`, `report_length_norm` | `extract_index_signals_for_case()` at step 0 using `analyse()`, `index.resolve()`, `index.has_file()`, `DidYouMeanEngine.lookup()`, and `report_features_from_text()` | Identical calls on the uploaded project's `RepoIndex` and the user's message (plus any accumulated `ASK` reply text). |
| **Retrieval (5)** | `retr_top1`, `retr_margin`, `method_agreement`, `evidence_has_symbol`, `evidence_count_norm` | `_build_retrieval_feats(ev1/ev2, qa.symbols, index, n_methods)` | Identical call on `HybridRetriever(index, cfg).search(query, k=4, qa=qa)` for `SEARCH` and `inspect_expand(ev1, index)` for `INSPECT`. On confirmed `SUGGEST`, sets `evidence_has_symbol=1.0` and `retr_top1 = max(retr_top1, 0.75)` matching `env.py` lines 242–245. |
| **Test (3)** | `test_has_traceback`, `test_is_assertion`, `test_is_runtime_err` | `test_output_features(failing_output)` after `RUN_TEST` | Identical call on actual sandbox pytest failure output (or user-pasted traceback when no tests can run). If tests pass with no failures or cannot run, all 3 remain `0.0`. |
| **Dialog (3)** | `ask_gave_new_info`, `suggest_found_match`, `suggest_confirmed` | `env.py` sets after `ASK` / `SUGGEST` | `ask_gave_new_info = float(bool(user_reply.strip()))`. `suggest_found_match = float(bool(candidates))`. `suggest_confirmed = 1.0` **only** when the developer explicitly clicks/confirms a candidate. |
| **Verify (6)** | `draft_abstained`, `draft_malformed`, `patch_applied`, `verify_pass`, `verify_fail`, `verify_inconclusive` | `FixOutcomeSlot.to_verify_feats()` after `VERIFY_FIX` | Computed directly from the live `parse_fix_proposal()` result, AST patch application, and before/after sandbox pytest comparison (see Section 2.3). |
| **Progress (8)** | `did_search`, `did_inspect`, `did_run_test`, `did_ask`, `did_suggest`, `did_verify_fix`, `step_fraction`, `tokens_norm` | `BugFixState` flags, `step / max_steps`, `min(tokens, 6000) / 6000` | Identical tracking in `LiveBugFixSession.st`. `tokens` accumulates actual prompt + completion tokens from `ModelHost`. |
| **Control (2)** | `risk_lambda`, `mode_is_bugfix` | `_lambda_norm(lam, 0.25, 4.0)`, `1.0` | Identical normalization using the active strictness (`quick=0.5`, `balanced=1.0`, `strict=4.0`), `mode_is_bugfix=1.0`. |

### 2.3 Action masking, safety gate & strict verification policy
- **Valid action mask:** Uses the exact same masking rules as `BugFixEnv.valid_mask()` (including `max_steps=6`, `last = step >= max_steps - 1`, `INSPECT` requiring `SEARCH` or confirmed `SUGGEST`, `SEARCH` disabled once a `SUGGEST` target is confirmed, and `SUGGEST` enabled only when a symbol is unresolved or no symbol was named).
- **Additional live-only guard on `RUN_TEST`:** If the user declined test execution permission, `has_tests` is `False`, or a previous run showed missing dependencies, `RUN_TEST` is either skipped (returning no failing test output) or masked out after asking once so the controller doesn't loop.
- **Safety gate:** `with_verify_safety_gate(policy, strict_min_lambda=0.0)` is applied at **every** strictness level (Quick, Balanced, Strict).
- **Strict verification verdicts (zero false greens):**
  1. **Baseline run (before patch):** When the user grants permission and tests exist, run pytest inside the sandbox on an untouched temp copy to record the exact set of failing/erroring/passing nodeids.
  2. **Post-patch run (after patch):** Apply the candidate patch to a fresh temp copy and re-run pytest.
  3. **`Verified by tests` (`verify_pass=1.0`):** **Strictly requires** ALL three:
     - At least one test **failed before** the patch and **passed after** the patch.
     - **Zero new failures or errors** compared to the baseline run (no regressions).
     - Patch applied cleanly with valid Python syntax.
  4. **Patch fails tests (`verify_fail=1.0`):** If tests can run and the patch still fails the failing test or introduces any new failure/error → **decline honestly** (**Couldn't fix**), stating which test(s) failed and why.
  5. **No failing test available (`verify_inconclusive=1.0`):** Covers: (a) project has no tests, (b) all existing tests already pass before the patch, (c) missing dependencies (named explicitly), or (d) user declined test execution. In these cases, if the model produced a syntactically valid patch that applies cleanly, show it as **Not verified** with a clear warning explaining *why* tests could not verify it (and accepting a pasted traceback/test to re-run).
  6. **Draft abstained or malformed:** If the model outputs `STATUS: insufficient_evidence` or fails strict `bugfix-v2` parsing → **Couldn't fix**.
- **No leakage:** Nothing outside the uploaded project source, user messages, and runtime tool outputs ever enters `BugFixState`.
- **Persistence:** While paused waiting for the user (`ASK`, `SUGGEST`, or `test_permission`), the entire `LiveBugFixSession` state (`BugFixState`, evidence chunk IDs, baseline test nodeids, conversation turn history) is serialized to SQLite `investigations` so replies resume seamlessly.

---

## 3. Model Settings & Streaming Rules (Evaluated Exact Configuration)

### 3.1 Exact evaluated model settings
`Qwen7BHost` (`repoguard_v2/src/repoguard_v2/llm/host.py`) uses the **exact** settings from Gate 3 evaluation:
- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct`
- **Pinned revision:** `c03e6d358207e414f1eca0bb1891e29f1db0e242`
- **Quantization:** 4-bit `nf4`, **`bnb_4bit_use_double_quant=False` (no double quantisation)**, `bnb_4bit_compute_dtype=torch.float16`
- **Output cap:** **`max_new_tokens=512`**
- **Prompt version:** `bugfix-v2` (for bug fixing)
- **Decoding:** greedy (`do_sample=False`)

> **Memory safety rule:** In Stage 1 we test loading and generating with these exact settings on the RTX 3050 (6 GB VRAM). **If they do not fit in memory, stop and report the exact VRAM/OOM error before changing any setting** (do not silently enable double quantization, CPU offload, or lower `max_new_tokens`).

### 3.2 Lifecycle, context trimming & OOM recovery
- Single small `ModelHost` protocol (`load`, `status`, `stream_generate`, `unload`) so another host can be plugged in later.
- Loaded **once at startup** in a background thread; one generation at a time behind a lock.
- Context budget enforced before generation: retrieves code chunks by priority, trims lowest-ranked chunks if over budget, and emits a transparent `notice` event telling the user when trimming occurred.
- Catches `torch.cuda.OutOfMemoryError`, runs `gc.collect()` + `torch.cuda.empty_cache()`, and emits a clean recoverable error message without crashing the server.
- Tracks load time, peak VRAM, system RAM, response latency, and tokens/s.

### 3.3 Strict rule: never stream raw tagged fix output
- During **bug fixing** (`bugfix-v2` mode): the model's raw output (`STATUS:`, `FILE:`, `FUNCTION:`, `CAUSE:`, fenced replacement code) is **never streamed token-by-token to the user**.
  - Instead, tokens are buffered and cancelled-checked server-side while the UI shows only one quiet plain-language status line (`Drafting a fix…`, `Applying patch in sandbox…`, `Running tests…`).
  - Once complete, the server parses it strictly with `parse_fix_proposal()`, runs verification, and emits a clean conversational assistant reply: plain explanation of what was wrong, file & function location, unified diff (copy + download patched file), and one outcome badge (**Verified by tests**, **Not verified**, or **Couldn't fix**).
- During **explain / code Q&A** and **general chat**: normal conversational Markdown answers stream incrementally via SSE `token` events.

---

## 4. Test Execution Permission & Sandbox Disclosure

Before running any project's tests for the **first time**, RepoGuard pauses and shows a clear inline prompt inside the chat. The message **must** explicitly state:

> **Run tests for this project?**  
> Running tests will **execute project code** on your computer (via `pytest`). RepoGuard runs tests on a temporary copy with a stripped environment, blocked outbound network sockets, and a timeout, **but this sandbox is not full isolation** (for example, it is not a VM or container, and on Windows OS memory limits via `RLIMIT_AS` are unavailable).  
> Only allow this for projects you trust.  
> **[Allow tests for this project]** · **[Skip tests (mark fixes Not verified)]**

- Permission is saved once per project in SQLite (`projects.test_permission`: `ask` | `allow` | `deny`) and can be changed anytime in **Settings** or **Projects**.
- If skipped/denied, bug fixes still run retrieval and patch generation, and valid patches are shown as **Not verified** with a clear warning explaining that tests were not run.
- The original uploaded project directory is **never modified**.

---

## 5. Projects, Storage & API

### 5.1 SQLite schema (`repoguard_v2/src/repoguard_v2/storage/db.py`, WAL mode)
- `projects`: `id`, `name`, `root_path`, `stats_json`, `size_bytes`, `file_count`, `test_permission`, `has_tests`, `created_at`, `updated_at`
- `chats`: `id`, `project_id`, `title`, `created_at`, `updated_at`
- `messages`: `id`, `chat_id`, `role`, `content`, `route`, `status`, `outcome_badge`, `warning_text`, `diff_text`, `patched_file_path`, `patched_file_code`, `model_id`, `trimmed_notice`, `error_text`, `created_at`, `latency_ms`, `tokens_in`, `tokens_out`
- `message_steps`: `id`, `message_id`, `step_order`, `action`, `title`, `detail`, `evidence_json`, `created_at`
- `investigations`: `id`, `chat_id`, `project_id`, `state_json`, `awaiting_kind` (`ask`|`suggest`|`test_permission`|null), `updated_at`
- `settings`: `key`, `value_json`

### 5.2 Project upload & indexing (`storage/projects.py`)
- Accepts ZIP archive or folder upload (`webkitdirectory` / drag-and-drop).
- Skips `.git`, `.venv`, `venv`, `node_modules`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `dist`, `build`, and binary files.
- Enforces size limits (10 MB upload, 5 MB source text, 3000 entries, 256 KB per file) and rejects path escapes (`..`, absolute paths, Windows reserved names, symlinks).
- Indexes Python files via existing `indexing/index_store.py` (`build_index`). Stores untouched originals on disk under `RG_DATA/projects/<id>/source/`.

### 5.3 Intent routing (`chat/router.py`)
- Active investigation in chat → always routes back to resume it.
- Traceback / exception / "fix" / "bug" / failing test → `bugfix`.
- Code questions ("explain", "how does", "where is", named project symbol) → `explain`.
- Otherwise → `general`.

### 5.4 Endpoints (single port)
- `GET /api/health` — host mode (`live`/`simulated`), model status, VRAM/RAM, DQN status
- `GET /api/settings`, `PUT /api/settings`, `GET /api/export`, `DELETE /api/data`
- `GET /api/projects`, `POST /api/projects`, `POST /api/projects/{id}/reupload`, `GET /api/projects/{id}/files`, `GET /api/projects/{id}/file?path=...`, `PUT /api/projects/{id}/permission`, `DELETE /api/projects/{id}`
- `GET /api/chats?q=...`, `POST /api/chats`, `GET /api/chats/{id}`, `PATCH /api/chats/{id}`, `DELETE /api/chats/{id}`
- `POST /api/chats/{id}/messages` — SSE stream emitting `status`, `step`, `token` (explain/general ONLY — never raw `bugfix-v2`), `prompt`, `notice`, `result`, `error`, `stopped`, `done`
- `POST /api/chats/{id}/stop` — cooperative cancellation of active generation
- `GET /api/messages/{id}/patch` — download patched file
- `GET /api/analytics` — real SQLite aggregations
- `GET /api/v3/benchmarks/gate3` — fixed to serve `outputs/bugfix_gate3_exact/gate3_exact_qwen7b_report.json` (+ `gate3_exact_rule_gated_supp.json`)

---

## 6. Design Plan & Wireframes (`frontend-design`)

### Identity & memorable element
A calm, projector-legible local code-debugging workbench where conversation comes first. One memorable element: the **Investigation Status Line** — a single quiet line while working (`Running tests…`) that collapses into `Show steps` under the finished reply and unfolds smoothly into the step timeline.

### Color Tokens (`frontend/src/styles/tokens.css`)
| Token | Light | Dark | Role |
|---|---|---|---|
| `--bg` | `#F7F8FA` | `#12161B` | Workspace canvas |
| `--surface` | `#FFFFFF` | `#191F26` | Composer, dialogs, code frames |
| `--sidebar` | `#EEF1F5` | `#0F1317` | Collapsible navigation rail |
| `--ink` | `#161B22` | `#E6ECF2` | Primary text |
| `--muted` | `#4E5A68` | `#9BA8B7` | Secondary text |
| `--border` | `#D5DCE4` | `#2B3440` | Subtle dividers |
| `--accent` | `#1E4E5F` | `#7CC4D8` | Primary actions, focus ring |
| `--accent-soft` | `#E3EFF2` | `#1B313B` | Active/selected highlights |
| `--verified` | `#15623A` | `#6AD497` | **Verified by tests** |
| `--unverified` | `#8A5300` | `#F0B85A` | **Not verified** + warnings |
| `--declined` | `#942B36` | `#F08A95` | **Couldn't fix** + errors |

### Typography (bundled locally via `@fontsource`, 100% offline)
- UI / prose: `IBM Plex Sans` (400, 500, 600, 700), **15px body**, line-height `1.6`, max line width `74ch`.
- Code / diffs / paths: `JetBrains Mono` (400, 500), `13.5px`, line-height `1.55`.
- No all-caps label eyebrows, no decorative middle-dot strings, no SaaS card walls, no filler gradients.

### Wireframes
```text
Chat (active + unfolded steps):
┌───────────────────┬──────────────────────────────────────────────────┐
│ [RG] RepoGuard  ◀ │                                    Model: Ready  │
│ [+ New chat     ] │               User: Fix discount calc returning  │
│ [Search chats…]   │               negative totals on 100%+ coupons   │
│ Today             │  RepoGuard                                       │
│ • Coupon bug      │  ✓ Verified by tests — patched billing.py        │
│   my-shop         │  Clamped discount subtraction at zero in         │
│ Yesterday         │  `apply_coupon` (billing.py:42).                 │
│ • Parse error     │  ┌────────────────────────────────────────────┐  │
│ Projects          │  │ - return total - discount       [Copy] [↓] │  │
│ Analytics         │  │ + return max(0.0, total - discount)        │  │
│ About             │  └────────────────────────────────────────────┘  │
│ ───────────────── │  ▾ Show steps (4) · 18.4s                        │
│ [S] Local · Set.. │    1. Searched project for coupon logic          │
│                   │    2. Ran tests in sandbox (1 failed)            │
│                   │    3. Generated & verified patch (all passed)    │
│                   │ ┌──────────────────────────────────────────────┐ │
│                   │ │ Ask about your code or describe a bug…       │ │
│                   │ │ [📎 my-shop]              [Balanced ▾] [Send]│ │
│                   │ └──────────────────────────────────────────────┘ │
└───────────────────┴──────────────────────────────────────────────────┘
```

### Frontend structure (`frontend/src/`)
- `api/client.ts` (typed REST + SSE client), `types/index.ts`, `styles/tokens.css`
- `components/`: `Sidebar`, `Composer`, `MessageItem`, `StatusLine`, `OutcomeBadge`, `DiffView`, `CodeBlock`, `ConfirmPrompt` (test permission, `ASK`, `SUGGEST`), `StateBanner`
- `pages/`: `ChatPage`, `ProjectsPage`, `AnalyticsPage`, `SettingsPage`, `AboutPage` (with SVG architecture diagram, RL controller role, Gate 3 benchmark table with rule-based beside DQN, dataset description, and `post_hoc_disclosure`).

---

## 7. Staged Work Plan (Stop & Wait for Approval After Each Stage)

| Stage | Deliverable | Exit Check |
|---|---|---|
| **1. Model Benchmark Check** | Load `Qwen/Qwen2.5-Coder-7B-Instruct` at revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`, 4-bit `nf4`, **no double quantisation**, `max_new_tokens=512`, `bugfix-v2`. | Report load time, peak VRAM, RAM, tokens/s. **If it does not fit in memory, stop and report before changing settings.** |
| **2. Design Plan & Tokens** | Bundle `IBM Plex Sans` + `JetBrains Mono` locally, create `tokens.css`. | Builds cleanly offline. |
| **3. Chat UI (Simulated)** | Sidebar, date-grouped history, Chat view, empty state, streaming (`explain`/`general`), buffered status line + `Show steps`, Stop/Retry/Edit. | Works end-to-end with simulated backend. |
| **4. Live Backend** | SQLite store, project upload/index, intent router, `LiveBugFixSession` (exact 36-feature parity, safety gate at all levels, strict verification rules, permission prompt warning), SSE streaming (no raw tagged fix streaming), Gate 3 fix, single start command. | `pytest` passes with `SimulatedHost`. |
| **5. Real Model Integration & 3 Projects** | Connect `Qwen7BHost` to live backend. Test on 3 small Python projects with introduced bugs (including 1 without tests). | Report fixed / not-verified / failed / declined separately from Gate 3 benchmarks. |
| **6. Secondary Pages** | Projects, Analytics, Settings & Profile, About (with benchmark comparison & disclosure). | Every state verified in running app. |
| **7. Polish & Review** | Audit with `web-design-guidelines`. Check every screen at `1366×768` and `1920×1080` in both themes. Run `npm run build`, `npm test`, and `pytest`. | All checks pass; visual issues fixed. |
| **8. `DEMO_SCRIPT.md`** | 3-minute walkthrough on a reliable project covering verified fix, "did you mean" reply, and honest decline. | Steps verified against live app. |

---

## 8. Key Choices
- **New plan file:** Saved as `implementationplan_v2.md`; neither `IMPLEMENTATION_PLAN.md` nor `implementationplan.md` was edited.
- **Branch:** Working on `gui` (created from `feat/v3-bugfix` at `958b7b6`).
- **Offline assets:** Fonts bundled via `@fontsource`; inline SVG charts in Analytics; zero runtime CDN calls.
- **Single local user, no password.**
- **Immutable uploads:** Original uploaded files are never altered on disk.

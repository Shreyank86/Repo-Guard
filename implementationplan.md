# RepoGuard GUI — Implementation Plan

> **Branch:** `gui` (branched from `feat/v3-bugfix` at `958b7b6`)  
> **Target Machine:** Developer laptop — RTX 3050 (6 GB VRAM), 24 GB RAM, Intel i7. Runs locally on a single port, offline after model download.  
> **Status:** Draft for review before Stage 1 execution.  
> **Note:** This plan replaces the earlier GUI direction in `IMPLEMENTATION_PLAN.md` and `frontend/src/ResearchWorkspace.tsx`.

---

## 1. Codebase Audit & What We Reuse

### Existing assets to reuse directly
| Area | File(s) | How we reuse it |
|---|---|---|
| Frontend shell | `frontend/` (React 19, `react-router-dom` 7, Tailwind 4, `lucide-react`, Vite 6, TypeScript, `marked`, `fflate`, `zod`) | Keep stack and build tooling; reorganize into small typed components, one API client, and one token stylesheet. |
| Model loading | `repoguard_v2/src/repoguard_v2/llm/backends.py` (`QwenBackend`) | Reuse 4-bit `nf4` BitsAndBytes loading logic behind a new streaming host interface. |
| Bug fixing core | `repoguard_v2/src/repoguard_v2/bugfix/{llm.py,env.py,verifier.py,sandbox.py,did_you_mean.py,controller_baselines.py,features.py,types.py}` | Reuse `bugfix-v2` prompt & strict parser, 8-action `BugFixEnv`, AST/patch verifier, isolated copy sandbox (stripped env, network block, timeout), symbol suggestion, DQN checkpoint, and safety gate. |
| Code Q&A & indexing | `repoguard_v2/src/repoguard_v2/{web.py,ingestion/python_parser.py,indexing/index_store.py,retrieval/hybrid.py}` | Reuse Python AST parser, chunk index store, hybrid retriever, and safe zip extraction rules. |
| One-command launcher | `repoguard_v2/scripts/start_app.py`, `repoguard_v2/scripts/ensure_bugfix_checkpoint.py` | Extend to support live/simulated host env config, SQLite init, frontend build, and single-port serving. |
| Benchmark reports | `repoguard_v2/outputs/bugfix_gate3_exact/gate3_exact_qwen7b_report.json` (+ `gate3_exact_rule_gated_supp.json`) | Serve exact zero-fallback Gate 3 results on `/api/v3/benchmarks/gate3` and render in About page. |

### Bugs / gaps found in existing code
1. **`/api/v3/benchmarks/gate3` serves the wrong report:** `bugfix/api.py` currently reads `outputs/bugfix_gate3/gate3_real_qwen7b_report.json` instead of `outputs/bugfix_gate3_exact/gate3_exact_qwen7b_report.json`. Must be updated to serve the exact zero-fallback report (plus `gate3_exact_rule_gated_supp.json` so rule-based gated results appear beside DQN).
2. **Safety gate not applied at every strictness level:** `bugfix/service.py` line 258 uses `with_verify_safety_gate(base, strict_min_lambda=1.0)`. The exact Gate 3 report selected `"all"` (`strict_min_lambda=0.0`). Must change to `0.0` so the safety gate applies at Quick (0.5), Balanced (1.0), and Strict (4.0).
3. **No live bug-fixing mode:** `bugfix/service.py` only replays recorded outcomes (`mode="demo"`) and rejects `mode="live"` with HTTP 503.
4. **No streaming / single-host model lifecycle:** `QwenBackend` loads lazily per backend, has no token streaming, no context trimming notice, and no CUDA OOM recovery.
5. **Frontend split between two apps:** `frontend/src/main.tsx` routes `/app/` to `ResearchWorkspace.tsx` and other paths to an IndexedDB browser-only preview (`preview.ts`). Both will be unified into the single chat-first app backed by FastAPI + SQLite.
6. **External/missing font & syntax highlighter bundling:** CSS currently falls back to system fonts; we will bundle fonts locally (no CDN) and add lightweight local syntax highlighting (zero runtime network calls).

---

## 2. Design Plan & Wireframes (`frontend-design`)

### Identity & Direction
A calm, high-legibility **local code-debugging workbench** where the conversation comes first and the RL controller, retriever, sandbox, and verifier stay quietly out of the way.

- **Memorable Element:** The **Investigation Status Line** — while RepoGuard works, a single quiet line sits above the answer (`Running tests…`, `Checking similar names…`, `Verifying patch…`). Once finished, it collapses neatly into `Show steps` under the assistant message and unfolds into a crisp stepped trace when clicked.
- **Avoided defaults:** No warm cream + terracotta palette, no neon/acid-green-on-black hacker look, no identical rounded SaaS card walls, no all-caps tracked eyebrows, no decorative middle-dot meta strings, no gradients used as filler.

### Color Tokens (`frontend/src/styles/tokens.css`)
High-contrast cool-paper light mode and deep slate-graphite dark mode, engineered to stay readable on classroom/demo projectors:

| Token | Light | Dark | Role |
|---|---|---|---|
| `--bg` | `#F7F8FA` | `#12161B` | Workspace canvas |
| `--surface` | `#FFFFFF` | `#191F26` | Composer, dialogs, code frames, active surfaces |
| `--sidebar` | `#EEF1F5` | `#0F1317` | Collapsible navigation rail |
| `--ink` | `#161B22` | `#E6ECF2` | Primary text (high contrast) |
| `--muted` | `#4E5A68` | `#9BA8B7` | Secondary text, hints, inactive items |
| `--border` | `#D5DCE4` | `#2B3440` | Subtle structural dividers |
| `--accent` | `#1E4E5F` | `#7CC4D8` | Primary actions, active links, focus ring (deep spruce-steel) |
| `--accent-soft` | `#E3EFF2` | `#1B313B` | Selected states, subtle highlights |
| `--verified` | `#15623A` | `#6AD497` | **Verified by tests** badge & diff additions |
| `--unverified` | `#8A5300` | `#F0B85A` | **Not verified** badge & trimming/permission notices |
| `--declined` | `#942B36` | `#F08A95` | **Couldn't fix** badge, errors, destructive actions |

### Type Scale (bundled locally, 100% offline)
- **Body / UI:** `IBM Plex Sans` (bundled via `@fontsource/ibm-plex-sans` weights 400, 500, 600, 700). Base size **15px**, line-height `1.6`, prose max-width `74ch`.
- **Code / Diffs / Paths:** `JetBrains Mono` (bundled via `@fontsource/jetbrains-mono` weights 400, 500). Size `13.5px`, line-height `1.55`.
- **Scale:** Page title `26px/1.25` (600), Section heading `18px/1.35` (600), Body `15px/1.6` (400), UI control `14px/1.4` (500), Caption / badge `12.5px/1.3` (500). No all-caps label eyebrows.

### Layout & Alignment
- **Chat (Home):** Full-height two-column shell (`260px` collapsible sidebar + centered `max-width: 780px` conversation column). Messages are left-aligned for scannability; user messages use a soft subtle pill anchored right (or clean tint band). Composer is pinned to the bottom.
- **Data pages (Projects / Analytics / Settings / About):** Left-aligned inside a `max-width: 1120px` content container with generous whitespace and hairline dividers instead of heavy nested cards.
- **Responsive:** Sidebar collapses to an icon rail on desktop and slides over as a drawer below `860px`. Verified at both `1366×768` and `1920×1080` in light and dark themes.
- **Accessibility & Motion:** Visible `:focus-visible` outline (`2px solid var(--accent)`), full keyboard navigation (`Ctrl/Cmd+K` search, `Esc` close/stop, `Enter` send / `Shift+Enter` newline), `prefers-reduced-motion` respected globally, one subtle height/opacity transition when unfolding `Show steps`.

### Wireframes

#### 1. Chat (Active + Unfolded Steps)
```text
┌───────────────────┬──────────────────────────────────────────────────┐
│ [RG] RepoGuard  ◀ │                                    Model: Ready  │
│ [+ New chat     ] │                                                  │
│ [Search chats…]   │               User: Fix discount calc returning  │
│                   │               negative totals on 100%+ coupons   │
│ Today             │                                                  │
│ • Coupon bug      │  RepoGuard                                       │
│   my-shop         │  ✓ Verified by tests — patched billing.py        │
│ • Explain pricing │                                                  │
│                   │  The discount was subtracted without clamping    │
│ Yesterday         │  at zero in `apply_coupon` (billing.py:42).      │
│ • Parse error     │  ┌────────────────────────────────────────────┐  │
│                   │  │ - return total - discount       [Copy] [↓] │  │
│ Projects          │  │ + return max(0.0, total - discount)        │  │
│ Analytics         │  └────────────────────────────────────────────┘  │
│ About             │  ▾ Show steps (4) · 18.4s                        │
│ ───────────────── │    1. Searched project for coupon logic          │
│ [S] Local · Set.. │    2. Ran tests in sandbox (1 failed)            │
│                   │    3. Generated & verified patch (all passed)    │
│                   │                                                  │
│                   │ ┌──────────────────────────────────────────────┐ │
│                   │ │ Ask about your code or describe a bug…       │ │
│                   │ │ [📎 my-shop]              [Balanced ▾] [Send]│ │
│                   │ └──────────────────────────────────────────────┘ │
└───────────────────┴──────────────────────────────────────────────────┘
```

#### 2. Chat (Empty State)
```text
┌───────────────────┬──────────────────────────────────────────────────┐
│ Sidebar           │                                    Model: Ready  │
│                   │                                                  │
│                   │          What are we debugging today?            │
│                   │   Attach a Python project to fix bugs, inspect   │
│                   │       code, or trace failing tests locally.      │
│                   │                                                  │
│                   │  [Fix a failing test]  [Explain a function]      │
│                   │  [Attach a project]    [Paste a traceback]       │
│                   │                                                  │
│                   │ ┌──────────────────────────────────────────────┐ │
│                   │ │ Ask about your code or describe a bug…       │ │
│                   │ │ [Attach project]          [Balanced ▾] [Send]│ │
│                   │ └──────────────────────────────────────────────┘ │
└───────────────────┴──────────────────────────────────────────────────┘
```

#### 3. Projects / Analytics / Settings / About
```text
Projects:   [Header + Upload folder/ZIP]
            Left: project list & size summary   Right: file tree + read-only viewer + Re-upload/Delete

Analytics:  [Header]  4 flat summary metrics (Requests, Verified, Not verified, Declined, Avg time/steps)
            Simple SVG/HTML charts with 1-line explanations (Outcomes over time, Results by project)

Settings:   Single-column sections: Profile (name/initials) | Theme (Light/Dark/System) |
            Default strictness (Quick/Balanced/Strict) | Test-running permissions per project |
            Model status & VRAM/RAM usage | Export chats (JSON) | Delete all data

About:      One SVG architecture diagram (User → Router → Controller → Sandbox/Verifier → Answer)
            Role of RL controller | Gate 3 benchmark table (rule-based beside DQN) + dataset + disclosure
```

### Design Plan Self-Critique (Pass 2)
- Switched from the existing `frontend/src/style.css` sage-green card-heavy layout to a crisper **cool paper + deep spruce-steel** palette with reserved semantic colors (`verified`, `unverified`, `declined`) so outcome badges stand out unmistakably at a glance on a projector.
- Replaced uppercase section eyebrows and card borders everywhere with clean typography and subtle whitespace/hairlines.
- Kept boldness focused in one element: the collapsing **Investigation Status Line**.

---

## 3. Part 1 — Live Backend Architecture

### 3.1 Model Host Abstraction (`repoguard_v2/src/repoguard_v2/llm/host.py`)
Single small protocol so another host (e.g., Ollama, vLLM, remote API) can be plugged in later:
- `ModelHost` Protocol:
  - `model_id: str`, `revision: str`, `prompt_version: str`, `backend: str`
  - `load() -> None`
  - `status() -> ModelStatus` (`ready` | `loading` | `unavailable` | `error`, load time, VRAM/RAM bytes, error message)
  - `stream_generate(messages, *, max_new_tokens, stop_event) -> Iterator[StreamChunk]`
  - `unload() -> None`
- **`Qwen7BHost`**:
  - Loads `Qwen/Qwen2.5-Coder-7B-Instruct` in 4-bit `nf4` (`bnb_4bit_compute_dtype=torch.float16`, double quant optional if needed for 6 GB VRAM) at exact evaluated revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`.
  - Loaded **once at startup** in a background thread so HTTP health & UI respond immediately while model warms up.
  - Serialized with a single generation lock (one request at a time).
  - Real token streaming using `transformers.TextIteratorStreamer` + cooperative `StoppingCriteria` tied to `stop_event` (supports Stop button cleanly).
  - Context/output caps tuned for 6 GB VRAM (exact values finalized after Stage 1 benchmark, e.g., `max_input_tokens=2048–2560`, `max_new_tokens=512–640`).
  - **Context trimming**: priority-trims retrieved code chunks to stay within token budget and returns `trimmed: true` + summary so the UI transparently notifies the user.
  - **OOM recovery**: catches `torch.cuda.OutOfMemoryError`, calls `gc.collect()` + `torch.cuda.empty_cache()`, retries once with a halved context budget, and if still failing emits a clean recoverable error event instead of crashing the server.
  - Measures and records load time, peak VRAM (`torch.cuda.max_memory_allocated`), RAM (`psutil`), and response time/tokens-per-second.
- **`SimulatedHost`**:
  - Deterministic, fast offline host for automated tests and Stage 3 UI development. Clearly labelled `simulated` in API status and UI badge.

### 3.2 Projects & Storage (`repoguard_v2/src/repoguard_v2/storage/`)
- **SQLite database** (`storage/db.py`, path: `RG_DATA/repoguard.db`, WAL mode enabled):
  - `projects` (`id`, `name`, `root_path`, `stats_json`, `size_bytes`, `file_count`, `test_permission` [`ask`|`allow`|`deny`], `has_tests`, `created_at`, `updated_at`)
  - `chats` (`id`, `project_id`, `title`, `created_at`, `updated_at`)
  - `messages` (`id`, `chat_id`, `role`, `content`, `route`, `status`, `outcome_badge`, `diff_text`, `patched_file_path`, `patched_file_code`, `model_id`, `trimmed_notice`, `error_text`, `created_at`, `latency_ms`, `tokens_in`, `tokens_out`)
  - `message_steps` (`id`, `message_id`, `step_order`, `action`, `title`, `detail`, `evidence_json`, `created_at`)
  - `investigations` (`id`, `chat_id`, `project_id`, `state_json`, `awaiting_kind` [`ask`|`suggest`|`test_permission`|null], `updated_at`) — persists multi-turn bug-fix investigations across replies!
  - `settings` (`key`, `value_json`) — theme, default strictness, profile name/initials.
- **Project Upload & Indexing** (`storage/projects.py`):
  - Accepts **ZIP archive** or **multiple files from folder picker** (`webkitdirectory` / drag-and-drop).
  - Skips `.git`, `.venv`, `venv`, `node_modules`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `dist`, `build`, binary files.
  - Enforces strict size limits (e.g., 10 MB upload / 5 MB source text / 3000 entries / 256 KB per file) and rejects path traversal (`..`, absolute paths, Windows reserved names, symlinks).
  - Indexes Python files with existing `indexing/index_store.py` (`build_index`) and persists raw original files untouched under `RG_DATA/projects/<id>/source/` + index under `RG_DATA/projects/<id>/index/`.
  - Detects presence of tests (`test_*.py`, `*_test.py`, `tests/`).

### 3.3 Conversation Routing & Live Bugfix Controller
- **Intent Router** (`chat/router.py`):
  - Routes each user message to `bugfix`, `explain`, or `general`.
  - Active investigation shortcut: if the chat has an open `investigations` row waiting for `ask`, `suggest`, or `test_permission`, route directly back to resuming that investigation.
  - Deterministic signals (tracebacks, `Error`/`Exception`, "fix", "bug", "failing test", pasted pytest output) → `bugfix`.
  - Code-question signals ("explain", "how does", "where is", "what does", named symbol in project) → `explain`.
  - Otherwise → `general` (or lightweight confirmation when ambiguous).
- **Live Bugfix Runner** (`bugfix/live_runner.py`):
  - Runs the existing `BugFixEnv` action loop with the loaded DQN checkpoint (or rule-based baseline) and **`with_verify_safety_gate(..., strict_min_lambda=0.0)`** at **every** strictness level.
  - Actions map cleanly to live operations on the uploaded project:
    - `SEARCH`: hybrid retrieval over the project's `RepoIndex`.
    - `INSPECT`: expand callers/callees/surrounding AST context.
    - `RUN_TEST`: **asks permission once per project** before the first run (saved in SQLite `projects.test_permission`). Runs pytest **only inside `bugfix/sandbox.py` on a fresh temp copy**. Detects missing dependencies and names them cleanly (proceeds without crashing, marking fix **Not verified**).
    - `ASK`: emits a normal assistant message asking for failing test / traceback / expected behavior; pauses investigation in SQLite.
    - `SUGGEST`: uses `bugfix/did_you_mean.py` to find similar symbols; emits a normal assistant message with up to 3 candidates; pauses until user confirms or rejects.
    - `VERIFY_FIX`: builds `bugfix-v2` prompt (with conversation history, evidence, pasted traceback, user answers), streams generation from `ModelHost`, parses strictly with `parse_fix_proposal`, applies patch to sandbox copy, runs tests if permitted & available.
    - `ANSWER_FIX`: returns plain conversational reply with root cause, file/function, unified diff, copy/download patched file, and badge: **Verified by tests** or **Not verified** (with reason, e.g., no tests / missing dependency / permission declined).
    - `ABSTAIN`: honest **Couldn't fix** assistant message explaining why and what would help next.
  - **No-test projects:** Accepts pasted traceback or test snippet directly as evidence, or proceeds with static syntax/AST verification and marks the result **Not verified**.
  - **Original upload stays strictly unchanged:** Patch downloads are served generated in memory from `patched_file_code`.
- **Explain / Code Q&A & General Chat** (`chat/assistant.py`):
  - `explain`: retrieves top-k chunks with `HybridRetriever`, passes recent chat turns + code chunks (trimmed if needed), streams conversational Markdown answer with cited file/line snippets.
  - `general`: passes recent chat turns, streams conversational Markdown answer.

### 3.4 API Contract (Single Port, FastAPI)
| Method & Path | Purpose |
|---|---|
| `GET /api/health` | Server health, host mode (`live`/`simulated`), model status, memory, DQN availability |
| `GET /api/settings` / `PUT /api/settings` | Local profile, theme, default strictness, export flag |
| `GET /api/export` | Export all chats/messages/steps as JSON |
| `DELETE /api/data` | Delete all local projects, chats, and settings (keeps model) |
| `GET /api/projects` | List projects with stats, size, test permission, `has_tests` |
| `POST /api/projects` | Upload ZIP or multipart folder files; validate, skip junk, index, persist |
| `POST /api/projects/{id}/reupload` | Replace project files while preserving ID/history links |
| `GET /api/projects/{id}/files` / `GET /api/projects/{id}/file?path=...` | File tree and read-only source viewer |
| `PUT /api/projects/{id}/permission` | Set `test_permission` (`allow` / `deny` / `ask`) |
| `DELETE /api/projects/{id}` | Remove project from disk and SQLite |
| `GET /api/chats?q=...` | List/search chats grouped client-side (Today / Yesterday / Previous 7 days / Older) |
| `POST /api/chats` | Create chat (optionally linked to a project) |
| `GET /api/chats/{id}` | Fetch chat, messages, steps, and active investigation status |
| `PATCH /api/chats/{id}` | Rename chat or attach/change project |
| `DELETE /api/chats/{id}` | Delete chat and its messages |
| `POST /api/chats/{id}/messages` | Send user message (or edit-and-resend / retry / reply to ASK/SUGGEST/permission) → returns **SSE stream** with real incremental events: `status`, `step`, `token`, `prompt`, `notice`, `result`, `error`, `stopped`, `done` |
| `POST /api/chats/{id}/stop` | Signal cooperative cancellation of active generation |
| `GET /api/messages/{id}/patch` | Download patched file (original upload untouched) |
| `GET /api/analytics` | Aggregated usage stats from SQLite: totals, verified/not-verified/declined, avg response time & steps, per-project breakdown, daily timeline |
| `GET /api/v3/benchmarks/gate3` | **Fixed:** serves `outputs/bugfix_gate3_exact/gate3_exact_qwen7b_report.json` (+ `gate3_exact_rule_gated_supp.json`) |

---

## 4. Part 2 — Frontend Structure (`frontend/src/`)

Small, strictly typed modules:
- `api/client.ts` — single typed API client + SSE stream parser (`AbortController` + stop endpoint).
- `styles/tokens.css` — design tokens, local `@fontsource` imports, typography scale, focus/reduced-motion rules.
- `types/index.ts` — shared TypeScript interfaces matching backend JSON contracts.
- `components/`
  - `Sidebar.tsx` — collapsible rail, New chat, Search, date-grouped history (Today / Yesterday / Previous 7 days / Older), inline rename/delete, project tag, Projects / Analytics / About links, Profile & Settings footer.
  - `Composer.tsx` — fixed bottom input, attach project (button + drag-and-drop ZIP/folder), active project chip, strictness picker (Quick / Balanced / Strict), Send / Stop buttons.
  - `MessageItem.tsx` — user message (with edit-and-resend) & assistant message (Markdown, copyable code blocks, retry, diff viewer, download patched file, outcome badge).
  - `StatusLine.tsx` — the signature collapsing `Show steps` investigation trace.
  - `OutcomeBadge.tsx` — icon + plain label: **Verified by tests**, **Not verified**, **Couldn't fix** (+ reason).
  - `DiffView.tsx` — clean unified diff viewer with Copy & Download patched file.
  - `CodeBlock.tsx` — lightweight local syntax highlighter (no external CDN) with copy button.
  - `ConfirmPrompt.tsx` — inline conversational prompts for test permission (once per project), `ASK`, and `SUGGEST` ("did you mean").
  - `StateBanner.tsx` — clear actionable states (no project, indexing, model loading, trimming notice, stopped, error).
- `pages/`
  - `ChatPage.tsx` — centered conversation home + empty state starter actions.
  - `ProjectsPage.tsx` — project list, file tree, read-only code viewer, size summary, re-upload, delete.
  - `AnalyticsPage.tsx` — user usage metrics & SVG charts with one-line explanations and empty states.
  - `SettingsPage.tsx` — local profile, theme (Light / Dark / System), default strictness, test permissions, model status & memory, export chats, delete all data.
  - `AboutPage.tsx` — SVG system diagram, RL controller role, Gate 3 benchmark table (rule-based beside DQN) from `/api/v3/benchmarks/gate3`, dataset summary, and `post_hoc_disclosure`.

---

## 5. Staged Work Plan (Stop & Wait for Approval After Each Stage)

| Stage | Deliverable | Exit Check |
|---|---|---|
| **1. Model Benchmark Check** | Test loading `Qwen/Qwen2.5-Coder-7B-Instruct` (4-bit `nf4`, pinned revision, `bugfix-v2`) on this RTX 3050 6 GB laptop. | Report load time, peak VRAM, system RAM, tokens/s, max safe context length. |
| **2. Design Plan & Tokens** | Confirm design plan/wireframes, bundle `IBM Plex Sans` + `JetBrains Mono` locally, create `tokens.css`. | Tokens & fonts build cleanly offline. |
| **3. Chat UI (Simulated)** | Build collapsible sidebar, date-grouped history, Chat view, empty state, streaming, `Show steps`, Stop/Retry/Edit, wired to simulated backend. | Works smoothly end-to-end in browser. |
| **4. Live Backend** | SQLite store, project upload/index, intent router, live bugfix controller (with safety gate at all levels), sandbox permission flow, SSE streaming + stop, Gate 3 endpoint fix, single start command. | Automated `pytest` suite passes using `SimulatedHost`. |
| **5. Real Model Integration & Test Projects** | Connect `Qwen7BHost` to live backend. Test on **3 small Python projects with introduced bugs** (including 1 without tests). | Report pass / not-verified / fail / declined counts separately from benchmark numbers, plus measured timings/VRAM. |
| **6. Secondary Pages** | Build Projects, Analytics, Settings & Profile, and About pages with real API data and helpful empty states. | Every state verified in running app. |
| **7. Polish & Full Verification** | Audit UI with `web-design-guidelines`. Check every screen in browser at `1366×768` and `1920×1080` in both Light and Dark themes. Run `npm run build`, `npm test`, and `pytest`. | Zero build/test failures; all visual issues fixed. |
| **8. `DEMO_SCRIPT.md`** | Write a crisp 3-minute walkthrough on a reliable project covering: (1) verified fix, (2) "did you mean" reply, (3) honest decline. | Rehearsed steps match live app behavior. |

---

## 6. Key Choices & Assumptions
- **Branching:** Working on `gui` (checked out from `feat/v3-bugfix` at `958b7b6`) so `feat/v3-bugfix` remains clean until merged.
- **Single local user, no password:** No login wall or Cognito requirement for local mode.
- **Offline font bundling:** Using `@fontsource` packages so typography renders identically offline after `npm run build`.
- **No external JS charting library required:** Simple, crisp, accessible inline SVG charts in Analytics keep bundle size small and contrast exact in both themes.
- **Original uploads are immutable:** Patches are previewed as diffs and downloaded on demand; uploaded project directories are never modified in place.
- **Benchmark vs. live separation:** Live tests on the 3 demo projects are reported separately from the committed Gate 3 evaluation numbers.

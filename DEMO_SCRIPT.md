# RepoGuard Demo Script (3 Minutes)

> **Setup before presenting:** Run `python repoguard_v2/scripts/start_app.py` (with `RG_GENERATOR=remote` and `RG_REMOTE_URL=<your-colab-tunnel>` when running against Colab Qwen2.5-Coder-7B-Instruct, or default simulated mode for offline dry runs). Open `http://127.0.0.1:8000/app/` in Chrome.

---

## 0:00 – 0:30 · Open & attach project
1. Start on the clean **Chat** screen (`What are we debugging today?`). Point out the collapsible sidebar (grouped history, search, Projects, Analytics, About, Settings) and the live model status pill in the top-right corner.
2. Click **Attach** → **Upload ZIP archive…** (or drag and drop the demo project ZIP onto the composer).
3. Show the active project chip appear beside the input, while original uploaded files stay untouched on disk.

## 0:30 – 1:25 · Verified fix (with one-time sandbox permission)
1. Type:  
   `Fix apply_discount returning negative totals when the discount exceeds the price.`
2. RepoGuard pauses once to ask for test permission — highlight the honest warning: running tests **executes project code** on a temp copy, with blocked network sockets and a timeout, and **is not full isolation**.
3. Click **Allow tests for this project**.
4. Watch the single quiet status line update (`Searching your project…`, `Running tests in sandbox…`, `Drafting a fix and verifying it…`). Note that raw `bugfix-v2` tagged output is **never** streamed to the user.
5. The reply lands with:
   - Root cause and location (`apply_discount` in `billing.py`)
   - Unified diff with **Copy diff** and **Download file**
   - Green badge: **Verified by tests** (failed before the patch, passed after, zero new failures)
6. Click **Show steps** to unfold the controller's investigation trace.

## 1:25 – 2:10 · "Did you mean" clarification
1. Type a bug report with a slight typo in the symbol name:  
   `aply_discont crashes on negative inputs`
2. RepoGuard pauses and offers candidate symbols from the project index instead of guessing silently.
3. Click **`apply_discount`** to confirm.
4. The investigation continues in place with the confirmed symbol as evidence.

## 2:10 – 2:40 · Honest decline
1. Type an unsolvable / underspecified report:  
   `Fix the impossible issue where the server fails randomly in production`
2. RepoGuard checks the project, sees insufficient verified evidence, and refuses honestly with the **Couldn't fix** badge and a clear next step (paste a failing test or traceback).

## 2:40 – 3:00 · Analytics & Benchmarks
1. Open **Analytics** to show live usage tracked in SQLite (requests, verified, not verified, declined, average time/steps).
2. Open **About** to show the architecture diagram, the RL controller's role, and the exact zero-fallback **Gate 3 benchmark results** (rule-based beside DQN) including the `post_hoc_disclosure`.

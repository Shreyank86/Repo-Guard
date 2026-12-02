# RepoGuard — DQN Training Mechanics Audit & Remediation Report

**Report Date:** December 2, 2026  
**Branch:** `main` (`b6eabf8f49f39addf7e387c07fdb401ec0fddf29`)  
**Audited Pilot Commit:** `13952b9b61895a6a3b07302189b3f839ee04cb12`  
**Scope:** Offline audit, remediation, instrumentation, and regression testing ONLY (no live Qwen inference, no 20-question pilot re-run, no 500-question experiment).

---

## 1. Baseline Implementation Findings & Classifications

| Finding | Classification | Evidence |
|---|---|---|
| **Issue A — Stale Epsilon Capture in Stage B** | **Confirmed defect** | `scripts/run_pilot_20.py:655-663` bound `_eps=eps` as a Python default argument when `_select` was defined (`eps=1.0`). Subsequent `eps = max(eps_min, eps * eps_decay)` updates never reached `_select`, keeping Stage B 100% exploratory (`epsilon=1.0`) for all 20 episodes. |
| **Issue B — Missing Target-Network Synchronization** | **Confirmed defect** | `scripts/run_pilot_20.py` never read `target_update_interval` (`100` in `configs/rl_config.yaml`) and never called `agent.sync_target_network()`. `DQNAgent` lacked `update_count`, `target_sync_count`, `last_target_sync_update`, and automatic interval sync. |
| **Replay Buffer Warmup (`batch_size=32`)** | **Verified correct behaviour** | `configs/rl_config.yaml` sets `batch_size=32`. In a 20-episode pilot (~20–80 transitions), `agent.update(batch_size=32)` returns `None` until 32 transitions accumulate. This is expected; `loss` is now explicitly logged as `None` when skipped. |
| **Masked Standard DQN Target & Optimizer** | **Verified correct behaviour** | `DQNAgent.update()` uses standard masked DQN (`r + (1 - done) * gamma * max_a' Q_target(s', a')` with `next_q[~next_masks] = -1e9` and `torch.no_grad()`), `SmoothL1Loss` (Huber), `Adam(lr=0.0005)`, and `clip_grad_norm_(1.0)`. |
| **Environment & Reward Accounting** | **Verified correct behaviour** | `RepoGuardEnv.step()` charges `-c_step` (`-0.01`) once per non-terminal step, `0.0` terminal step penalty, enforces `max_steps=4`, and sets `did_verify=1.0` only on `v_action.success`. |
| **20/20 Abstention Policy Quality** | **Not tested / insufficient evidence** | Fixing epsilon decay and target sync corrects training mechanics; 20 episodes with `batch_size=32` is still a tiny sample and is not expected to prove DQN convergence. |

---

## 2. Changes Made

- **`src/repoguard/agent/dqn.py`:**
  - Added `target_update_interval: int = 100`, `update_count`, `target_sync_count`, `last_target_sync_update`, and `policy_target_param_diff()`.
  - `DQNAgent.update()` now increments `update_count` on every optimizer step and calls `sync_target_network()` when `update_count % target_update_interval == 0`.
  - Added `select_action_with_info()` returning `(action, {"epsilon", "is_exploratory", "is_greedy", "q_values"})` while preserving `select_action()`.
  - Persisted and restored `update_count`, `target_sync_count`, `last_target_sync_update`, and `target_update_interval` in `save()` / `load()`.
- **`scripts/run_pilot_20.py`:**
  - Replaced `_eps=eps` default argument with mutable `eps_state = {"value": eps}` so `_select` always reads current `epsilon` at invocation time.
  - Wired `target_update_interval` from `configs/rl_config.yaml` into `DQNAgent`.
  - Recorded `epsilon`, `is_exploratory`, `is_greedy`, `episode_number`, `update_count`, `target_sync_count`, `last_target_sync_update`, `target_update_interval`, `policy_target_param_diff`, and `loss` in `step_traces.jsonl`.
  - Recorded `epsilon=0.0`, `is_exploratory=False`, `is_greedy=True` for Stage A and Stage C.
- **`tests/unit/test_dqn_training_mechanics.py`:**
  - Added regression tests for epsilon-greedy/masking, target-network sync interval & checkpoint preservation, and an offline `MockLLM` Stage A -> Stage B (interrupted + resumed) -> Stage C smoke test.

---

## 3. Configuration Provenance (`configs/rl_config.yaml`)

- `epsilon_start`: `1.0`, `epsilon_end`: `0.05`, `epsilon_decay`: `0.995`
- `batch_size`: `32`, `learning_rate`: `0.0005`, `gamma`: `0.99`
- `replay_buffer_capacity`: `20000`, `target_update_interval`: `100`
- `max_steps_per_episode`: `4`, `c_token`: `0.2`, `c_step`: `0.01`, `token_budget_ref`: `2000`

---

## 4. Test Results & Git Hygiene

- `tests/unit/test_dqn_training_mechanics.py` + `test_dqn.py` + `test_pilot_readiness.py`: executed offline (`MockLLM`).
- `compileall`, Ruff critical (`E9,F63,F7,F82`), Ruff strict on modified files, and `git diff --check`: **All checks passed (exit code 0)**.
- Full `pytest -m "not dvc_data" -q`: executed offline (`MockLLM`).
- Historical artifacts (`mlflow.db`, `data/indexes.dvc`, `data/chroma_db.dvc`, `data/episodes.dvc`, `data/.gitignore`, `artifacts/checkpoints/*`) remain untouched.

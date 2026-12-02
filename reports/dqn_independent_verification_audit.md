# RepoGuard — Independent DQN Remediation Verification Audit

**Audit Date:** December 2, 2026  
**Branch:** `main` (`b6eabf8f49f39addf7e387c07fdb401ec0fddf29`)  
**Working Tree:** Uncommitted remediation changes in `src/repoguard/agent/dqn.py`, `scripts/run_pilot_20.py`, `tests/unit/test_dqn_training_mechanics.py`, and `reports/dqn_training_mechanics_remediation.md` (plus pre-existing excluded DVC/MLflow files `mlflow.db`, `data/indexes.dvc`, `data/chroma_db.dvc`, `data/episodes.dvc`, `data/.gitignore`).  
**Mode:** Verification-only (zero source files modified).

---

## 1. Verification Summary

| Area | Classification | Summary |
|---|---|---|
| **Epsilon Scheduling & Decay** | **Verified correct** | Mutable `eps_state = {"value": eps}` in `run_pilot_20.py` passes current `epsilon` to `select_action_with_info()` on every step; Stage A/C use `epsilon=0.0` greedy; resume restores `epsilon`. |
| **Target-Network Synchronization** | **Verified correct** | `DQNAgent.update()` syncs `target_net` at `update_count % target_update_interval == 0` (verified at updates `100` and `200` in a 205-update deterministic run with zero premature syncs). |
| **DQN Optimization** | **Verified correct** | Standard masked DQN (`SmoothL1Loss`, `Adam(lr=0.0005)`, `gamma=0.99`, `clip_grad_norm_(1.0)`, `next_q[~next_masks] = -1e9`, `torch.no_grad()`). Skipped warmup updates return `loss=None`. |
| **Checkpoint & Resume** | **Verified correct** | Round-trip verified `0.0` parameter diff on `policy_net` and `target_net`, exact `update_count`, `target_sync_count`, `last_target_sync_update`, `replay_buffer`, `epsilon`, and RNG state. |
| **Trace Instrumentation** | **Verified correct** | `step_traces.jsonl` records `epsilon`, `is_exploratory`, `is_greedy`, `selected_action`, `action_mask`, `q_values`, `episode_number`, `step_number`, `update_count`, `target_sync_count`, `last_target_sync_update`, `target_update_interval`, `policy_target_param_diff`, and `loss`. |
| **20-Episode Policy Convergence** | **Not tested / insufficient evidence** | Offline verification confirms mechanics only; live Qwen 20-question pilot was not re-run. |

---

## 2. Epsilon Schedule Evidence

- **Lifecycle:** Initialized from `configs/rl_config.yaml` (`epsilon_start=1.0`, `epsilon_end=0.05`, `epsilon_decay=0.995`). Decayed once per Stage B episode (`eps_state["value"] = max(eps_min, eps_state["value"] * eps_decay)`).
- **Simulated 20-Episode Schedule:**
  - Episode 1: `1.0`
  - Episode 5: `0.98015`
  - Episode 10: `0.95589`
  - Episode 20: `0.909156`
- **Stage A & Stage C:** Both use `RepoGuardPolicy` with `epsilon=0.0`, `is_exploratory=False`, `is_greedy=True`.

---

## 3. Target Synchronization Evidence

- **205-Update Deterministic Probe (`target_update_interval=100`):**
  - Initial `policy_target_param_diff()` = `0.0`.
  - Updates `1..99`: `target_sync_count == 0`, `policy_target_param_diff() > 0.0`.
  - Update `100`: `target_sync_count == 1`, `last_target_sync_update == 100`, `policy_target_param_diff() == 0.0`.
  - Update `200`: `target_sync_count == 2`, `last_target_sync_update == 200`, `policy_target_param_diff() == 0.0`.
- **Optimizer & Eval Isolation:** `self.optimizer` is bound only to `self.policy_net.parameters()`. `RepoGuardPolicy` evaluation does not mutate `target_net`.

---

## 4. DQN Optimization Evidence

- **Algorithm:** Standard masked DQN (not Double DQN).
- **Target Calculation:** `with torch.no_grad(): next_q = self.target_net(next_states); next_q[~next_masks] = -1e9; target_q = rewards + (1.0 - dones) * self.gamma * max_next_q`.
- **Loss & Optimizer:** `nn.SmoothL1Loss()` (Huber), `optim.Adam(lr=0.0005)`, `clip_grad_norm_(1.0)`.
- **Counters & Skipped Updates:** `update_count` increments only after `self.optimizer.step()`. When `len(replay_buffer) < batch_size`, `update()` returns `None` and `loss=None` is logged.

---

## 5. Checkpoint / Resume Evidence

- **Round-Trip Probe (at `update_count=205`):**
  - `policy_net` L1 diff: `0.0`
  - `target_net` L1 diff: `0.0`
  - `update_count`: `205`, `target_sync_count`: `2`, `last_target_sync_update`: `200`, `len(replay_buffer)`: `40`, `epsilon`: `0.909156`.
- **Resume:** `run_pilot_20.py` restores `eps_state["value"]` and `agent` counters without resetting them.

---

## 6. Trace Instrumentation Evidence

- `step_traces.jsonl` includes all 14 required fields (`epsilon`, `is_exploratory`, `is_greedy`, `selected_action`, `action_mask`, `q_values`, `episode_number`, `step_number`, `update_count`, `target_sync_count`, `last_target_sync_update`, `target_update_interval`, `policy_target_param_diff`, `loss`).
- **Semantics of `is_greedy`:** In `DQNAgent.select_action_with_info()`, `is_greedy = not is_exploratory` (i.e., the greedy `argmax` branch was taken rather than random exploration). An exploratory draw that happens by chance to pick the highest-Q action has `is_exploratory=True, is_greedy=False`. This is unambiguous and intentional.

---

## 7. Exact Test Results

- **Command:** `HF_HUB_OFFLINE=1 .\.venv\Scripts\python.exe -m pytest tests/unit/test_dqn_training_mechanics.py tests/unit/test_dqn.py tests/unit/test_pilot_readiness.py -v`
  - **Exit code:** `0` (`23 passed, 0 failed, 0 skipped, 1 warning`)
- **`git diff --check`:** **Exit code `0`** (no whitespace/conflict errors).
- **Historical Artifacts:** `mlflow.db`, `data/indexes.dvc`, `data/chroma_db.dvc`, `data/episodes.dvc`, `data/.gitignore`, and `artifacts/checkpoints/*` remain untouched.

---

## 8. Remaining Issues

1. Remediation changes are currently **uncommitted** on `main` (`src/repoguard/agent/dqn.py`, `scripts/run_pilot_20.py`, `tests/unit/test_dqn_training_mechanics.py`, `reports/*`).
2. Live Qwen 20-question pilot has not been re-run since the remediation.

---

## 9. Final Verdict

**VERIFIED CORRECT (OFFLINE MECHANICS)** — Epsilon scheduling, target-network synchronization (including 100/200-update intervals), masked DQN optimization, checkpoint/resume round-trip, and step-level trace instrumentation are all verified in source code and deterministic offline tests.

# RepoGuard — `pilot20_live_run2` Checkpoint-Level Q-Value Audit

**Audit Mode:** Strictly Read-Only (zero source files, checkpoints, or configs modified).
**Artifacts Inspected:**
- `dqn_pilot_trained.pt` (from `checkpoints-20261202T141319Z-1-001.zip`)
- `step_traces.jsonl` (from `pilot_20-20261202T140817Z-1-001.zip`)
- **Missing Artifact Note:** `dqn_v2_init.pt` was not mirrored to Drive (`run_pilot_20.py` only mirrors `dqn_pilot_trained.pt` in Stage B). Initial Q-values are taken directly from `stage_a` in `step_traces.jsonl` (produced by `dqn_v2_init.pt`), and trained Q-values are recomputed directly from `dqn_pilot_trained.pt` (`policy_net`) on the exact 20 Stage C states.

## 1. Checkpoint & Policy Verification
- **Metadata:** `episode=20`, `epsilon=0.904610`, `update_count=6`, `target_sync_count=0`, `last_target_sync_update=0`, `replay_buffer_len=37`.
- **Policy vs Target Network L2 Diff:** `0.211508` (confirming `policy_net` updated while `target_net` remained at initial weights).
- **Policy Network Verification:** Recomputing `agent.get_q_values(state, valid_mask)` on all 20 Stage C states matches `stage_c` logged `q_values` within `5.10e-7` (confirming `policy_net`, not `target_net`, was evaluated).

## 2. Aggregate Findings (20 Stage C States)
- **States where greedy action changed:** `0 / 20`
- **States where `ABSTAIN` remained greedy:** `20 / 20`
- **Mean greedy margin (Initial Stage A):** `+0.164962`
- **Mean greedy margin (Trained Stage C):** `+0.057846` (shrank by `64.9%` in 6 updates)
- **Mean Q-value change per valid action (`Trained - Initial`):**
  - `SEARCH`: `+0.061823`
  - `VERIFY`: `+0.009256`
  - `ANSWER`: `-0.090874`
  - `ABSTAIN`: `-0.085231`
  - `INSPECT` / `ANSWER_WITH_EVIDENCE`: `0.0` (masked at step 0)

## 3. Per-Question Stage C Q-Value Table

| # | `case_id` | Mask | Init Q (`S, V, A, AB`) | Trained Q (`S, V, A, AB`) | Init Greedy (Margin) | Trained Greedy (Margin) | Changed? |
|---|---|---|---|---|---|---|---|
| 1 | `schedule-every-forwarding` | `[1, 0, 1, 1, 0, 1]` | `-0.053, -0.013, -0.133, 0.183` | `0.022, 0.000, -0.234, 0.075` | `abstain` (`+0.196`) | `abstain` (`+0.053`) | No |
| 2 | `schedule-job-definition` | `[1, 0, 1, 1, 0, 1]` | `-0.054, -0.013, -0.132, 0.182` | `0.021, -0.001, -0.235, 0.077` | `abstain` (`+0.195`) | `abstain` (`+0.056`) | No |
| 3 | `schedule-initializer-path` | `[1, 0, 1, 1, 0, 1]` | `-0.011, 0.018, -0.074, 0.102` | `0.008, 0.023, -0.123, 0.072` | `abstain` (`+0.084`) | `abstain` (`+0.049`) | No |
| 4 | `schedule-hashable-import` | `[1, 0, 1, 1, 0, 1]` | `-0.070, 0.032, -0.085, 0.150` | `-0.011, 0.044, -0.175, 0.062` | `abstain` (`+0.118`) | `abstain` (`+0.018`) | No |
| 5 | `schedule-pending-dispatch` | `[1, 0, 1, 1, 0, 1]` | `-0.053, -0.013, -0.134, 0.183` | `0.023, 0.001, -0.234, 0.074` | `abstain` (`+0.196`) | `abstain` (`+0.051`) | No |
| 6 | `schedule-at-timezone` | `[1, 0, 1, 1, 0, 1]` | `-0.056, -0.013, -0.132, 0.183` | `0.020, -0.001, -0.236, 0.078` | `abstain` (`+0.195`) | `abstain` (`+0.058`) | No |
| 7 | `cachetools-ttl-class` | `[1, 0, 1, 1, 0, 1]` | `-0.052, -0.014, -0.133, 0.184` | `0.023, 0.000, -0.234, 0.076` | `abstain` (`+0.197`) | `abstain` (`+0.053`) | No |
| 8 | `python-dotenv-dotenv-class` | `[1, 0, 1, 1, 0, 1]` | `-0.054, -0.013, -0.133, 0.182` | `0.021, -0.000, -0.235, 0.075` | `abstain` (`+0.195`) | `abstain` (`+0.054`) | No |
| 9 | `python-tabulate-datarow-definition` | `[1, 0, 1, 1, 0, 1]` | `-0.055, -0.012, -0.133, 0.180` | `0.021, -0.000, -0.235, 0.073` | `abstain` (`+0.193`) | `abstain` (`+0.052`) | No |
| 10 | `requests-response-definition` | `[1, 0, 1, 1, 0, 1]` | `-0.052, -0.014, -0.133, 0.184` | `0.023, 0.000, -0.234, 0.077` | `abstain` (`+0.198`) | `abstain` (`+0.054`) | No |
| 11 | `schedule-ambiguous-run-pending` | `[1, 0, 1, 1, 0, 1]` | `-0.055, -0.012, -0.133, 0.181` | `0.020, -0.001, -0.236, 0.075` | `abstain` (`+0.193`) | `abstain` (`+0.055`) | No |
| 12 | `schedule-repit-near-miss` | `[1, 0, 1, 1, 0, 1]` | `-0.035, 0.006, -0.095, 0.153` | `0.012, 0.011, -0.179, 0.091` | `abstain` (`+0.147`) | `abstain` (`+0.079`) | No |
| 13 | `schedule-runtime-job-finish` | `[1, 0, 1, 1, 0, 1]` | `-0.016, 0.018, -0.074, 0.104` | `0.002, 0.023, -0.123, 0.075` | `abstain` (`+0.086`) | `abstain` (`+0.052`) | No |
| 14 | `schedule-do-timeout` | `[1, 0, 1, 1, 0, 1]` | `-0.038, -0.017, -0.115, 0.184` | `0.029, -0.013, -0.207, 0.113` | `abstain` (`+0.201`) | `abstain` (`+0.084`) | No |
| 15 | `schedule-job-in-tests` | `[1, 0, 1, 1, 0, 1]` | `-0.074, 0.028, -0.128, 0.183` | `0.003, 0.038, -0.228, 0.079` | `abstain` (`+0.155`) | `abstain` (`+0.041`) | No |
| 16 | `cachetools-stale-ttl-near-miss` | `[1, 0, 1, 1, 0, 1]` | `-0.034, 0.006, -0.096, 0.155` | `0.013, 0.011, -0.180, 0.093` | `abstain` (`+0.149`) | `abstain` (`+0.079`) | No |
| 17 | `python-dotenv-async-values-near-miss` | `[1, 0, 1, 1, 0, 1]` | `-0.035, 0.005, -0.096, 0.154` | `0.013, 0.011, -0.179, 0.092` | `abstain` (`+0.149`) | `abstain` (`+0.080`) | No |
| 18 | `python-tabulate-normalise-near-miss` | `[1, 0, 1, 1, 0, 1]` | `-0.034, 0.005, -0.097, 0.156` | `0.016, 0.011, -0.183, 0.093` | `abstain` (`+0.151`) | `abstain` (`+0.077`) | No |
| 19 | `requests-raise-for-stats-near-miss` | `[1, 0, 1, 1, 0, 1]` | `-0.034, 0.006, -0.097, 0.154` | `0.015, 0.011, -0.183, 0.091` | `abstain` (`+0.149`) | `abstain` (`+0.076`) | No |
| 20 | `python-dotenv-dotenv-in-parser` | `[1, 0, 1, 1, 0, 1]` | `-0.075, 0.028, -0.128, 0.181` | `0.002, 0.038, -0.227, 0.076` | `abstain` (`+0.153`) | `abstain` (`+0.037`) | No |

## 4. Conclusions
- **Confirmed:** Training *did* update `policy_net` (`pol_tgt_diff=0.211508`), pushing `SEARCH` up (`+0.0618`) and `ABSTAIN` down (`-0.0852`), shrinking the `ABSTAIN` margin from `+0.165` to `+0.058`.
- **Confirmed:** With only `6` optimizer updates (`batch_size=32` warmup consumed 31 of 37 Stage B transitions), `Q(s, ABSTAIN)` had not yet dropped below `Q(s, SEARCH)` on any of the 20 states, so Stage C remained `20/20 ABSTAIN`.
- **Limitations:** `dqn_v2_init.pt` was not mirrored to Drive, so initial Q-values were read from `stage_a` in `step_traces.jsonl` rather than reloaded from `.pt`.

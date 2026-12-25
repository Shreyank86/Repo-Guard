"""Ensure the Demo BugFix Double DQN checkpoint exists (trains on train+val if missing).

Never touches held-out test repositories (requests, python-tabulate).
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gate3_real_eval import _dedup_tables, train_dqn

from repoguard_v2.bugfix.env import BUGFIX_ACTIONS, DEFAULT_BUGFIX_CFG, BugFixEnv
from repoguard_v2.bugfix.outcomes import load_outcome_tables

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "bugfix_v3" / "real_outcomes_exact_bugfix-v2_qwen7b.jsonl"
DEMO_DIR = Path(__file__).resolve().parents[1] / "outputs" / "demo"


def ensure_checkpoint(force: bool = False) -> Path:
    ckpt_path = DEMO_DIR / "bugfix_dqn.pt"
    meta_path = DEMO_DIR / "bugfix_dqn.json"
    if not force and ckpt_path.is_file() and meta_path.is_file():
        return ckpt_path

    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cannot build bugfix_dqn.pt: missing {DATA_PATH}")

    torch.set_num_threads(1)
    tables, _ = _dedup_tables(load_outcome_tables(DATA_PATH))
    tr_std = [t for t in tables if t.split == "train"]
    va_std = [t for t in tables if t.split == "validation"]
    te_std = [t for t in tables if t.split == "test"]
    cfg = copy.deepcopy(DEFAULT_BUGFIX_CFG)

    print(f"[checkpoint] Training BugFix DQN on train={len(tr_std)}, val={len(va_std)} (test held out)...")
    best_agent = None
    best_info = {"best_val_reward": -1e18}
    for seed in (0, 1, 2):
        agent, info = train_dqn(tr_std, va_std, cfg, seed=seed, episodes=4000, eval_every=500)
        if info["best_val_reward"] > best_info["best_val_reward"]:
            best_info = info
            best_agent = agent

    assert best_agent is not None
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_agent.state_dict(), ckpt_path)
    meta = {
        "name": "RepoGuard v3 BugFix Double DQN (exact zero-fallback)",
        "checkpoint": ckpt_path.name,
        "obs_dim": BugFixEnv.obs_dim,
        "n_actions": BugFixEnv.n_actions,
        "actions": list(BUGFIX_ACTIONS),
        "hidden": cfg["dqn"]["hidden"],
        "selected_seed": best_info["seed"],
        "best_val_reward": best_info["best_val_reward"],
        "val_selected_gate_mode": "all",
        "val_selected_gate_min_lambda": 0.0,
        "train_repos": sorted({t.repo for t in tr_std}),
        "val_repos": sorted({t.repo for t in va_std}),
        "held_out_test_repos": sorted({t.repo for t in te_std}),
        "source_provenance": tables[0].metadata,
        "created_date": time.strftime("%Y-%m-%d"),
        "cfg": cfg,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[checkpoint] Saved -> {ckpt_path} (seed={best_info['seed']}, val={best_info['best_val_reward']})")
    return ckpt_path


if __name__ == "__main__":
    ensure_checkpoint(force="--force" in sys.argv)

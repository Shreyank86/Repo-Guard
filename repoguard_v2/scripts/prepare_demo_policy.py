"""Rebuild a seed-0 DQN from the published real-Qwen outcome tables on CPU."""

import hashlib
import json
import os
from pathlib import Path

import torch

from repoguard_v2.config import PROJECT_ROOT, load_config
from repoguard_v2.controller.env import RepoGuardEnv
from repoguard_v2.controller.train import evaluate_policy, greedy, train_dqn
from repoguard_v2.controller import baselines
from repoguard_v2.pipeline import outcome_tables
from repoguard_v2.seeding import set_seed


def main():
    cfg = load_config(
        overrides={
            "llm.backend": "cached",
            "llm.cached_model_id": "Qwen/Qwen2.5-Coder-3B-Instruct@main:nf4",
        }
    )
    set_seed(0)
    torch.set_num_threads(1)
    train, val, test = [outcome_tables(cfg, s) for s in ("train", "validation", "test")]
    envs = [RepoGuardEnv(t, cfg, seed=i) for i, t in enumerate((train, val, test))]
    agent, history = train_dqn(envs[0], envs[1], val, cfg, 0)
    dest = Path(os.getenv("RG_CHECKPOINT", PROJECT_ROOT / "outputs/demo/dqn.pt"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.state_dict(), dest)
    print("Checkpoint", dest, flush=True)
    print("SHA256", hashlib.sha256(dest.read_bytes()).hexdigest())
    from repoguard_v2.evaluation.metrics import compute, flat

    scores = {}
    for name, policy in [("rule_based", baselines.make_rule_based(cfg)), ("dqn", greedy(agent))]:
        records = evaluate_policy(envs[2], policy, test, [1.0])[1.0]
        scores[name] = flat(compute(records))
    dest.with_suffix(".json").write_text(
        json.dumps({"seed": 0, "history": history, "heldout": scores}, indent=2)
    )
    print(scores)


if __name__ == "__main__":
    main()

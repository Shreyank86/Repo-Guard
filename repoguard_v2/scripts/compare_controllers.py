"""Train a supervised next-action baseline and evaluate feature ablations on Qwen replay."""

import copy
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from repoguard_v2.config import PROJECT_ROOT, load_config
from repoguard_v2.controller.baselines import make_rule_based
from repoguard_v2.controller.dqn import mlp
from repoguard_v2.controller.env import RepoGuardEnv
from repoguard_v2.controller.train import train_dqn, evaluate_policy, greedy
from repoguard_v2.evaluation.metrics import compute, flat
from repoguard_v2.experiments.run import feature_mask
from repoguard_v2.pipeline import outcome_tables
from repoguard_v2.seeding import set_seed


def oracle_examples(env, train):
    """Label reachable training states using exhaustive legal action returns."""
    inputs, targets = [], []

    def explore(state):
        values = np.full(state.n_actions, -np.inf)
        for action in np.flatnonzero(state.valid_mask()):
            branch = copy.copy(state)
            branch.st = copy.deepcopy(state.st)
            branch.record = copy.deepcopy(state.record)
            branch.generated = state.generated.copy()
            _, reward, done, _ = branch.step(action)
            values[action] = reward if done else reward + env.cfg["rl"]["gamma"] * explore(branch)
        inputs.append(state.obs())
        targets.append(int(values.argmax()))
        return values.max()

    for table in train:
        for lam in env.cfg["rl"]["lambda_grid"]:
            env.reset(table, lam)
            explore(env)
    return torch.from_numpy(np.stack(inputs)).float(), torch.tensor(targets)


def fit_mlp(examples, validation, val_env, cfg, seed):
    set_seed(seed)
    x, y = examples
    net = mlp(val_env.obs_dim, cfg["dqn"]["hidden"], val_env.n_actions)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)

    def policy(obs, mask, env):
        with torch.no_grad():
            logits = net(torch.from_numpy(obs).float()).numpy()
        return int(np.where(mask, logits, -np.inf).argmax())

    best_score = -np.inf
    best_state = copy.deepcopy(net.state_dict())
    for epoch in range(30):
        for batch in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            nn.functional.cross_entropy(net(x[batch]), y[batch]).backward()
            opt.step()
        if (epoch + 1) % 5 == 0:
            runs = evaluate_policy(val_env, policy, validation, cfg["rl"]["lambda_grid"])
            score = np.mean([compute(records)["mean_reward"] for records in runs.values()])
            if score > best_score:
                best_score, best_state = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return policy


def main():
    torch.set_num_threads(1)
    cfg = load_config(
        overrides={
            "llm.backend": "cached",
            "llm.cached_model_id": "Qwen/Qwen2.5-Coder-3B-Instruct@main:nf4",
        }
    )
    train, val, test = [outcome_tables(cfg, s) for s in ("train", "validation", "test")]
    examples = oracle_examples(RepoGuardEnv(train, cfg), train)
    rows = []
    for name, group, seeds in [
        ("rule_based", None, [0]),
        ("supervised_mlp", None, range(5)),
        ("dqn", None, range(5)),
        ("dqn_no_retrieval_features", "retrieval", range(3)),
        ("dqn_no_verification_features", "verification", range(3)),
    ]:
        for seed in seeds:
            mask = feature_mask((group,)) if group else None
            tr, va, te = [
                RepoGuardEnv(t, cfg, mask, seed=i) for i, t in enumerate((train, val, test))
            ]
            if name == "rule_based":
                policy = make_rule_based(cfg)
            elif name == "supervised_mlp":
                policy = fit_mlp(examples, val, va, cfg, seed)
            else:
                agent, _ = train_dqn(tr, va, val, cfg, seed)
                policy = greedy(agent)
            results = evaluate_policy(te, policy, test, cfg["rl"]["lambda_grid"])
            for lam, records in results.items():
                rows.append(dict(controller=name, seed=seed, risk=lam, **flat(compute(records))))
            target = PROJECT_ROOT / "docs" / "controller_comparison.csv"
            with target.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            print(name, seed, flush=True)


if __name__ == "__main__":
    main()

"""Training and evaluation loops for the RL controllers.

* Training samples a random training question and a log-uniform lambda each episode.
* Every ``eval_every`` episodes the greedy policy is evaluated on the VALIDATION split over
  the lambda grid; the checkpoint with the best mean validation reward is kept (model
  selection never looks at the test split).
* Collapse detection: if the greedy policy abstains on >= 95 % of validation questions
  (while ~60 % are answerable) the evaluation is flagged ``always_abstain_collapse``.
  The same check is reported for the untrained network, because v1's fresh network
  already preferred ABSTAIN.
"""

from __future__ import annotations

import copy
import statistics
from typing import Any, Callable

import numpy as np

from repoguard_v2.controller.dqn import DQNAgent
from repoguard_v2.controller.env import ABSTAIN, ACTIONS, EpisodeRecord, RepoGuardEnv, run_episode
from repoguard_v2.controller.outcomes import OutcomeTable
from repoguard_v2.controller.reinforce import ReinforceAgent

COLLAPSE_SHARE = 0.95


def evaluate_policy(env: RepoGuardEnv, policy: Callable, tables: list[OutcomeTable], lambdas: list[float]) -> dict[float, list[EpisodeRecord]]:
    return {lam: [copy.deepcopy(run_episode(env, policy, t, lam)) for t in tables] for lam in lambdas}


def greedy(agent) -> Callable:
    return lambda obs, mask, env: agent.act(obs, mask, greedy=True)


def summarise(recs_by_lam: dict[float, list[EpisodeRecord]]) -> dict[str, Any]:
    all_recs = [r for rs in recs_by_lam.values() for r in rs]
    abstain = sum(r.actions[-1] == ACTIONS[ABSTAIN] or r.outcome.startswith("abstain") for r in all_recs)
    final_abstain_action = sum(r.actions[-1] == ACTIONS[ABSTAIN] for r in all_recs) / len(all_recs)
    return {
        "mean_reward": statistics.fmean(r.reward for r in all_recs),
        "abstain_share": abstain / len(all_recs),
        "controller_abstain_share": final_abstain_action,
        "always_abstain_collapse": final_abstain_action >= COLLAPSE_SHARE,
        "by_lambda_reward": {lam: round(statistics.fmean(r.reward for r in rs), 4) for lam, rs in recs_by_lam.items()},
    }


def train_dqn(train_env: RepoGuardEnv, val_env: RepoGuardEnv, val_tables: list[OutcomeTable],
              cfg: dict[str, Any], seed: int, log: Callable[[dict], None] | None = None,
              eval_every: int = 500) -> tuple[DQNAgent, list[dict[str, Any]]]:
    agent = DQNAgent(train_env.obs_dim, train_env.n_actions, cfg, seed)
    lambdas = cfg["rl"]["lambda_grid"]
    history = [{"episode": 0, "phase": "untrained", **summarise(evaluate_policy(val_env, greedy(agent), val_tables, lambdas))}]
    best, best_state = history[0]["mean_reward"], copy.deepcopy(agent.state_dict())
    losses: list[float] = []
    returns: list[float] = []
    for ep in range(1, cfg["dqn"]["episodes"] + 1):
        obs, done, total = train_env.reset(), False, 0.0
        while not done:
            mask = train_env.valid_mask()
            a = agent.act(obs, mask)
            obs2, r, done, info = train_env.step(a)
            agent.remember(obs, a, r, obs2, done, info["mask"])
            loss = agent.update()
            if loss is not None:
                losses.append(loss)
            obs, total = obs2, total + r
        returns.append(total)
        if ep % eval_every == 0:
            s = summarise(evaluate_policy(val_env, greedy(agent), val_tables, lambdas))
            row = {"episode": ep, "phase": "train", "epsilon": round(agent.epsilon(), 4),
                   "train_return_avg": round(statistics.fmean(returns[-eval_every:]), 4),
                   "loss_avg": round(statistics.fmean(losses[-500:]), 5) if losses else None,
                   "updates": agent.updates, "target_syncs": agent.syncs, **s}
            history.append(row)
            if log:
                log(row)
            if s["mean_reward"] > best and not s["always_abstain_collapse"]:
                best, best_state = s["mean_reward"], copy.deepcopy(agent.state_dict())
    agent.load_state_dict(best_state)
    return agent, history


def train_reinforce(train_env: RepoGuardEnv, val_env: RepoGuardEnv, val_tables: list[OutcomeTable],
                    cfg: dict[str, Any], seed: int, log: Callable[[dict], None] | None = None,
                    eval_every: int = 500) -> tuple[ReinforceAgent, list[dict[str, Any]]]:
    agent = ReinforceAgent(train_env.obs_dim, train_env.n_actions, cfg, seed)
    lambdas = cfg["rl"]["lambda_grid"]
    history = [{"episode": 0, "phase": "untrained", **summarise(evaluate_policy(val_env, greedy(agent), val_tables, lambdas))}]
    best, best_state = history[0]["mean_reward"], copy.deepcopy(agent.state_dict())
    returns: list[float] = []
    for ep in range(1, cfg["reinforce"]["episodes"] + 1):
        obs, done, total = train_env.reset(), False, 0.0
        while not done:
            a = agent.act(obs, train_env.valid_mask())
            obs, r, done, _ = train_env.step(a)
            agent.record_reward(r)
            total += r
        agent.finish_episode()
        returns.append(total)
        if ep % eval_every == 0:
            s = summarise(evaluate_policy(val_env, greedy(agent), val_tables, lambdas))
            row = {"episode": ep, "phase": "train", "train_return_avg": round(statistics.fmean(returns[-eval_every:]), 4),
                   "updates": agent.updates, **s}
            history.append(row)
            if log:
                log(row)
            if s["mean_reward"] > best and not s["always_abstain_collapse"]:
                best, best_state = s["mean_reward"], copy.deepcopy(agent.state_dict())
    agent.load_state_dict(best_state)
    return agent, history


def tune_threshold(env: RepoGuardEnv, tables: list[OutcomeTable], lambdas: list[float]) -> dict[float, float]:
    """Pick tau per lambda on the TRAINING split for the static retrieval-confidence gate."""
    from repoguard_v2.controller.baselines import make_threshold  # noqa: PLC0415
    taus = {}
    for lam in lambdas:
        best = max(np.linspace(0, 1, 41), key=lambda tau: statistics.fmean(
            r.reward for r in evaluate_policy(env, make_threshold({lam: float(tau)}), tables, [lam])[lam]))
        taus[lam] = round(float(best), 4)
    return taus


def supervised_dataset(env: RepoGuardEnv, tables: list[OutcomeTable]) -> tuple[np.ndarray, np.ndarray]:
    """Features after SEARCH + VERIFY (lambda fixed at 1); label = evidence answer at L1 is correct."""
    from repoguard_v2.controller.env import SEARCH, VERIFY  # noqa: PLC0415
    xs, ys = [], []
    for t in tables:
        env.reset(t, 1.0)
        env.step(SEARCH)
        obs, _, _, _ = env.step(VERIFY)
        xs.append(obs)
        ys.append(float(t.levels[1].graded["outcome"] == "correct"))
    return np.array(xs), np.array(ys)

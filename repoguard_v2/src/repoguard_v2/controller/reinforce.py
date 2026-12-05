r"""REINFORCE (Monte-Carlo policy gradient) with a running baseline and entropy bonus.

The policy pi_theta(a|s) is a softmax over valid actions. After each episode,

    G_t = sum_{k>=t} gamma^(k-t) r_k                    (return from step t)
    loss = - sum_t (G_t - b) * log pi(a_t|s_t) - beta * H(pi(.|s_t))

b = exponential moving average of returns (reduces variance without bias);
beta = entropy coefficient (keeps exploring, discourages collapsing onto one action).
On-policy: each episode is used once, so it typically needs more episodes than DQN.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from repoguard_v2.controller.dqn import mlp


class ReinforceAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: dict[str, Any], seed: int = 0) -> None:
        c = cfg["reinforce"]
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        random.seed(seed)
        self.net = mlp(obs_dim, c["hidden"], n_actions)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"])
        self.gamma, self.beta, self.mom = cfg["rl"]["gamma"], c["entropy_coef"], c["baseline_momentum"]
        self.baseline = 0.0
        self.episode: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        self.updates = 0

    def _dist(self, obs: np.ndarray, mask: np.ndarray) -> torch.distributions.Categorical:
        logits = self.net(torch.as_tensor(obs, dtype=torch.float32)[None])[0]
        logits = logits.masked_fill(~torch.as_tensor(mask), -1e9)
        return torch.distributions.Categorical(logits=logits)

    def act(self, obs: np.ndarray, mask: np.ndarray, greedy: bool = False) -> int:
        if greedy:
            with torch.no_grad():
                return int(self._dist(obs, mask).probs.argmax())
        d = self._dist(obs, mask)
        a = d.sample()
        self.episode.append((d.log_prob(a), d.entropy(), 0.0))
        return int(a)

    def record_reward(self, r: float) -> None:
        lp, ent, _ = self.episode[-1]
        self.episode[-1] = (lp, ent, r)

    def finish_episode(self) -> float:
        rewards = [r for _, _, r in self.episode]
        returns, g = [], 0.0
        for r in reversed(rewards):
            g = r + self.gamma * g
            returns.append(g)
        returns.reverse()
        loss = torch.zeros(())
        for (lp, ent, _), g in zip(self.episode, returns):
            loss = loss - (g - self.baseline) * lp - self.beta * ent
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
        self.opt.step()
        self.baseline = self.mom * self.baseline + (1 - self.mom) * returns[0]
        self.episode.clear()
        self.updates += 1
        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {"algo": "reinforce", "net": self.net.state_dict(), "baseline": self.baseline, "updates": self.updates}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.net.load_state_dict(d["net"])
        self.baseline, self.updates = d["baseline"], d["updates"]

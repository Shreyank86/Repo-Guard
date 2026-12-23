r"""Double DQN with action masking.

Q-learning learns Q(s, a) = expected return after taking a in s and acting well afterwards.
The network Q_theta is trained towards the target

    y = r + gamma * (1 - done) * Q_target(s', argmax_{a' valid} Q_theta(s', a'))

("Double" DQN: the online net picks a', the target net evaluates it, which reduces the
over-estimation of plain DQN). Loss = Huber(Q_theta(s, a) - y). Invalid actions are masked
to -inf both when acting and inside the target.

Why DQN suits this problem: 6 discrete actions, short episodes (<= 4 steps), and replay
lets every saved transition be reused many times (sample-efficient, off-policy).
"""

from __future__ import annotations

import random
from collections import deque
from typing import Any

import numpy as np
import torch
from torch import nn


def mlp(inp: int, hidden: list[int], out: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(inp, h), nn.ReLU()]
        inp = h
    layers.append(nn.Linear(inp, out))
    return nn.Sequential(*layers)


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: dict[str, Any], seed: int = 0) -> None:
        c = cfg["dqn"]
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.n_actions, self.gamma = n_actions, cfg["rl"]["gamma"]
        self.q = mlp(obs_dim, c["hidden"], n_actions)
        self.q_target = mlp(obs_dim, c["hidden"], n_actions)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=c["lr"], weight_decay=float(c.get("weight_decay", 0.0)))
        self.buffer: deque = deque(maxlen=c["buffer_size"])
        self.batch, self.warmup, self.sync_every = c["batch_size"], c["warmup"], c["target_sync_every"]
        self.double = c["double_dqn"]
        self.eps_start, self.eps_end, self.eps_steps = c["eps_start"], c["eps_end"], c["eps_decay_steps"]
        self.env_steps = self.updates = self.syncs = 0

    def epsilon(self) -> float:
        frac = min(1.0, self.env_steps / self.eps_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()

    def act(self, obs: np.ndarray, mask: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon():
            return self.rng.choice(np.flatnonzero(mask).tolist())
        q = self.q_values(obs)
        q[~mask] = -np.inf
        return int(np.argmax(q))

    def remember(self, s, a, r, s2, done, mask2) -> None:
        self.buffer.append((s, a, r, s2, float(done), mask2))
        self.env_steps += 1

    def update(self) -> float | None:
        if len(self.buffer) < max(self.warmup, self.batch):
            return None
        batch = self.rng.sample(self.buffer, self.batch)
        s, a, r, s2, d, m2 = (np.array(x) for x in zip(*batch))
        s, s2 = torch.as_tensor(s, dtype=torch.float32), torch.as_tensor(s2, dtype=torch.float32)
        a = torch.as_tensor(a, dtype=torch.long)[:, None]
        r, d = torch.as_tensor(r, dtype=torch.float32), torch.as_tensor(d, dtype=torch.float32)
        m2 = torch.as_tensor(m2, dtype=torch.bool)
        q_sa = self.q(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            q_next_t = self.q_target(s2)
            if self.double:
                q_next_o = self.q(s2).masked_fill(~m2, -1e9)
                a2 = q_next_o.argmax(1, keepdim=True)
                q_next = q_next_t.gather(1, a2).squeeze(1)
            else:
                q_next = q_next_t.masked_fill(~m2, -1e9).max(1).values
            q_next = torch.where(m2.any(1), q_next, torch.zeros_like(q_next))  # terminal rows have no valid a'
            y = r + self.gamma * (1 - d) * q_next
        loss = nn.functional.smooth_l1_loss(q_sa, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        if self.updates % self.sync_every == 0:
            self.q_target.load_state_dict(self.q.state_dict())
            self.syncs += 1
        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {"algo": "double_dqn", "q": self.q.state_dict(), "q_target": self.q_target.state_dict(),
                "env_steps": self.env_steps, "updates": self.updates, "syncs": self.syncs}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.q.load_state_dict(d["q"])
        self.q_target.load_state_dict(d["q_target"])
        self.env_steps, self.updates, self.syncs = d["env_steps"], d["updates"], d["syncs"]

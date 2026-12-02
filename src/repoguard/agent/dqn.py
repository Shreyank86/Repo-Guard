"""Deep Q-Network (DQN) Agent for RepoGuard.

Owner: Member 3 (RL Environment, Training & Model Integration)

Architecture:
- State input: 18 features (StateVector)
- Action output: 6 Q-values (RLAction)
- Experience Replay Buffer + Target Network + Action Masking + Huber Loss
"""

from __future__ import annotations

import collections
import contextlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

STATE_SCHEMA_VERSION = "v2_18dim"


def validate_checkpoint_schema(
    checkpoint: Any,
    expected_state_dim: int = 18,
    expected_action_dim: int = 6,
    expected_algo: str | None = None,
) -> None:
    """Validate checkpoint schema version, dimensions, and required fields."""
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint payload type: expected dict, got {type(checkpoint).__name__}.")

    if "state_schema_version" not in checkpoint or checkpoint["state_schema_version"] is None:
        raise ValueError(
            "Incompatible legacy checkpoint: missing 'state_schema_version' "
            f"(expected {STATE_SCHEMA_VERSION!r}). Refusing to load."
        )
    schema_ver = checkpoint["state_schema_version"]
    if schema_ver != STATE_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible checkpoint state_schema_version {schema_ver!r}; "
            f"expected {STATE_SCHEMA_VERSION!r}."
        )

    required = ("policy_net", "state_dim", "action_dim")
    missing = [k for k in required if k not in checkpoint]
    if missing:
        raise ValueError(f"Checkpoint missing required fields: {missing}.")

    ckpt_state_dim = int(checkpoint["state_dim"])
    if ckpt_state_dim != expected_state_dim:
        raise ValueError(
            f"Incompatible checkpoint state_dim={ckpt_state_dim}; expected {expected_state_dim}."
        )

    ckpt_action_dim = int(checkpoint["action_dim"])
    if ckpt_action_dim != expected_action_dim:
        raise ValueError(
            f"Incompatible checkpoint action_dim={ckpt_action_dim}; expected {expected_action_dim}."
        )

    if expected_algo is not None:
        ckpt_algo = checkpoint.get("algo") or (checkpoint.get("metadata") or {}).get("algo")
        if ckpt_algo is None or not str(ckpt_algo).strip():
            raise ValueError(
                f"Checkpoint missing required algorithm identity 'algo' (expected {expected_algo!r})."
            )
        if str(ckpt_algo).lower() != expected_algo.lower():
            raise ValueError(
                f"Incompatible checkpoint algo={ckpt_algo!r}; expected {expected_algo!r}."
            )


class QNetwork(nn.Module):
    """MLP estimating state-action Q-values Q(s, a)."""

    def __init__(self, state_dim: int = 18, action_dim: int = 6, hidden_dims: tuple[int, ...] = (128, 64)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = state_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, action_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer with action mask tracking."""

    def __init__(self, capacity: int = 20000) -> None:
        self.capacity = capacity
        self.buffer: collections.deque[tuple[np.ndarray, int, float, np.ndarray, bool, list[bool]]] = (
            collections.deque(maxlen=capacity)
        )

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        valid_mask: list[bool],
    ) -> None:
        self.buffer.append((state, action, reward, next_state, done, valid_mask))

    def sample(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, masks = zip(*batch, strict=False)

        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=device),
            torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1),
            torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=device),
            torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(masks), dtype=torch.bool, device=device),
        )

    def get_state(self) -> list[tuple[np.ndarray, int, float, np.ndarray, bool, list[bool]]]:
        """Return raw list of transitions for serialization."""
        return list(self.buffer)

    def load_state(self, transitions: list[tuple[np.ndarray, int, float, np.ndarray, bool, list[bool]]]) -> None:
        """Restore transitions into the replay buffer."""
        self.buffer = collections.deque(transitions, maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """Deep Q-Network Agent with valid-action masking and target updates."""

    def __init__(
        self,
        state_dim: int = 18,
        action_dim: int = 6,
        learning_rate: float = 0.0005,
        gamma: float = 0.99,
        buffer_capacity: int = 20000,
        target_update_interval: int = 100,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.target_update_interval = int(target_update_interval)
        self.device = torch.device(device)

        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        self.update_count: int = 0
        self.target_sync_count: int = 0
        self.last_target_sync_update: int = 0

    def sync_target_network(self) -> None:
        """Copy weights from policy network to target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_sync_count += 1
        self.last_target_sync_update = self.update_count

    def policy_target_param_diff(self) -> float:
        """Return L2 norm of parameter difference between policy_net and target_net."""
        total_sq = 0.0
        with torch.no_grad():
            for p_pol, p_tgt in zip(
                self.policy_net.parameters(), self.target_net.parameters(), strict=True
            ):
                diff = p_pol.detach() - p_tgt.detach()
                total_sq += float((diff * diff).sum().item())
        return float(total_sq**0.5)

    def get_q_values(
        self,
        state: np.ndarray | list[float],
        valid_mask: list[bool] | None = None,
    ) -> list[float]:
        """Return raw Q-values for all actions (optionally masking invalid actions to -1e9)."""
        state_tensor = torch.tensor(np.array(state), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze(0).clone()
            if valid_mask is not None:
                for i, valid in enumerate(valid_mask):
                    if not valid:
                        q_values[i] = -1e9
        return [float(x) for x in q_values.cpu().tolist()]

    def select_action_with_info(
        self,
        state: np.ndarray | list[float],
        epsilon: float = 0.0,
        valid_mask: list[bool] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Select action with epsilon-greedy exploration and return selection diagnostics."""
        if valid_mask is None:
            valid_mask = [True] * self.action_dim

        valid_actions = [i for i, valid in enumerate(valid_mask) if valid]
        if not valid_actions:
            valid_actions = list(range(self.action_dim))

        q_values = self.get_q_values(state, valid_mask=valid_mask)
        if random.random() < epsilon:
            action = random.choice(valid_actions)
            is_exploratory = True
        else:
            action = int(np.argmax(q_values))
            is_exploratory = False

        return action, {
            "epsilon": float(epsilon),
            "is_exploratory": is_exploratory,
            "is_greedy": not is_exploratory,
            "q_values": q_values,
        }

    def select_action(
        self,
        state: np.ndarray | list[float],
        epsilon: float = 0.0,
        valid_mask: list[bool] | None = None,
    ) -> int:
        """Select action with epsilon-greedy exploration and action masking."""
        action, _ = self.select_action_with_info(state, epsilon=epsilon, valid_mask=valid_mask)
        return action

    def update(self, batch_size: int = 32) -> float | None:
        """Sample from replay buffer and perform one gradient descent update."""
        if len(self.replay_buffer) < batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = self.replay_buffer.sample(
            batch_size, device=self.device
        )

        # Current Q: Q(s, a)
        current_q = self.policy_net(states).gather(1, actions)

        # Target Q: r + gamma * max_a' Q_target(s', a') [with valid action masking]
        with torch.no_grad():
            next_q = self.target_net(next_states)
            # Apply mask to target Q
            next_q[~next_masks] = -1e9
            max_next_q = next_q.max(dim=1, keepdim=True)[0]
            # Replace any all-masked rows with 0.0
            max_next_q[max_next_q < -1e8] = 0.0
            target_q = rewards + (1.0 - dones) * self.gamma * max_next_q

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.update_count += 1
        if self.target_update_interval > 0 and self.update_count % self.target_update_interval == 0:
            self.sync_target_network()

        return float(loss.item())

    def save(self, checkpoint_path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        """Save policy, optimizer, replay buffer, RNG states, and metadata atomically."""
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        rng_state = {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        }

        checkpoint_data = {
            "algo": "dqn",
            "state_schema_version": STATE_SCHEMA_VERSION,
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "gamma": self.gamma,
            "target_update_interval": self.target_update_interval,
            "update_count": self.update_count,
            "target_sync_count": self.target_sync_count,
            "last_target_sync_update": self.last_target_sync_update,
            "replay_buffer": self.replay_buffer.get_state(),
            "rng_state": rng_state,
            "metadata": metadata or {},
        }

        # Atomic write to temporary file first
        tmp_path = path.with_suffix(f"{path.suffix}.tmp.{random.randint(10000, 99999)}")
        torch.save(checkpoint_data, str(tmp_path))
        tmp_path.replace(path)

        # Post-save verification: confirm file exists and decodes properly
        verified = torch.load(str(path), map_location="cpu", weights_only=False)
        assert "policy_net" in verified, f"Corrupted checkpoint saved at {path}"
        assert verified.get("state_schema_version") == STATE_SCHEMA_VERSION

    def load(self, checkpoint_path: str | Path, restore_rng: bool = True) -> dict[str, Any]:
        """Load policy weights, replay buffer, and RNG state from checkpoint."""
        checkpoint = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        validate_checkpoint_schema(
            checkpoint,
            expected_state_dim=self.state_dim,
            expected_action_dim=self.action_dim,
            expected_algo="dqn",
        )
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        if "target_net" in checkpoint:
            self.target_net.load_state_dict(checkpoint["target_net"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if "replay_buffer" in checkpoint and checkpoint["replay_buffer"] is not None:
            self.replay_buffer.load_state(checkpoint["replay_buffer"])
        self.update_count = int(checkpoint.get("update_count", 0))
        self.target_sync_count = int(checkpoint.get("target_sync_count", 0))
        self.last_target_sync_update = int(checkpoint.get("last_target_sync_update", 0))
        if "target_update_interval" in checkpoint and checkpoint["target_update_interval"] is not None:
            self.target_update_interval = int(checkpoint["target_update_interval"])

        if restore_rng and "rng_state" in checkpoint and checkpoint["rng_state"]:
            rng = checkpoint["rng_state"]
            if "torch" in rng and rng["torch"] is not None:
                torch.set_rng_state(rng["torch"])
            if "cuda" in rng and rng["cuda"] is not None and torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.set_rng_state_all(rng["cuda"])
            if "numpy" in rng and rng["numpy"] is not None:
                np.random.set_state(rng["numpy"])
            if "python" in rng and rng["python"] is not None:
                random.setstate(rng["python"])

        return checkpoint.get("metadata", {})

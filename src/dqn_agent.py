from __future__ import annotations

from pathlib import Path
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReplayBuffer:
    """Fixed-capacity ring buffer with fast, non-destructive uniform sampling."""

    def __init__(self, capacity: int, state_dim: int, seed: int = 0) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive.")

        self.capacity = capacity
        self.state_dim = state_dim
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = 1.0 if terminated else 0.0

        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if batch_size > self.size:
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from buffer of size={self.size}."
            )
        indices = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )


class QNetwork(nn.Module):
    """Standard MLP Q-network using LeakyReLU to prevent dead neurons."""

    def __init__(
        self, state_dim: int = 10, action_dim: int = 3, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, action_dim)

        for layer in (self.fc1, self.fc2):
            nn.init.kaiming_normal_(
                layer.weight, a=0.01, nonlinearity="leaky_relu"
            )
            nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.leaky_relu(self.fc1(x), negative_slope=0.01)
        x = F.leaky_relu(self.fc2(x), negative_slope=0.01)
        return self.out(x)


class DuelingQNetwork(nn.Module):
    """
    Dueling Q-Network: separates State Value V(s) from Action Advantage A(s, a):
      Q(s, a) = V(s) + (A(s, a) - mean_a A(s, a))
    Keeps self.fc1, self.fc2, and self.out attributes so visualization/inspection
    helpers work seamlessly across both architectures.
    """

    def __init__(
        self, state_dim: int = 25, action_dim: int = 3, hidden_dim: int = 192
    ) -> None:
        super().__init__()
        adv_hidden = max(64, hidden_dim // 2)
        val_hidden = max(64, hidden_dim // 2)

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, adv_hidden)
        self.out = nn.Linear(adv_hidden, action_dim)

        self.val_fc = nn.Linear(hidden_dim, val_hidden)
        self.val_out = nn.Linear(val_hidden, 1)

        for layer in (self.fc1, self.fc2, self.val_fc):
            nn.init.kaiming_normal_(
                layer.weight, a=0.01, nonlinearity="leaky_relu"
            )
            nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.xavier_uniform_(self.val_out.weight)
        nn.init.zeros_(self.val_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.leaky_relu(self.fc1(x), negative_slope=0.01)
        adv_h = F.leaky_relu(self.fc2(h1), negative_slope=0.01)
        adv = self.out(adv_h)

        val_h = F.leaky_relu(self.val_fc(h1), negative_slope=0.01)
        val = self.val_out(val_h)

        return val + (adv - adv.mean(dim=-1, keepdim=True))


def _build_net(
    arch: str, state_dim: int, action_dim: int, hidden_dim: int
) -> nn.Module:
    if arch == "mlp":
        return QNetwork(state_dim, action_dim, hidden_dim)
    if arch == "dueling":
        return DuelingQNetwork(state_dim, action_dim, hidden_dim)
    raise ValueError(f"Unsupported arch '{arch}'. Expected 'mlp' or 'dueling'.")


class DoubleDQNAgent:
    """Double DQN agent supporting standard MLP and Dueling networks."""

    def __init__(
        self,
        state_dim: int = 10,
        action_dim: int = 3,
        hidden_dim: int = 128,
        arch: str = "mlp",
        lr: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_capacity: int = 50_000,
        min_buffer_size: int = 1_000,
        target_update_freq: int = 500,
        grad_clip_norm: float = 10.0,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.arch = arch
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.min_buffer_size = max(min_buffer_size, batch_size)
        self.target_update_freq = target_update_freq
        self.grad_clip_norm = grad_clip_norm
        self.device = torch.device(device)

        torch.manual_seed(seed)
        self.action_rng = random.Random(seed)

        self.online_net = _build_net(arch, state_dim, action_dim, hidden_dim).to(
            self.device
        )
        self.target_net = _build_net(arch, state_dim, action_dim, hidden_dim).to(
            self.device
        )
        self.sync_target_network()
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(
            capacity=buffer_capacity, state_dim=state_dim, seed=seed
        )
        self.update_steps = 0

    def sync_target_network(self) -> None:
        self.target_net.load_state_dict(self.online_net.state_dict())

    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        if epsilon > 0.0 and self.action_rng.random() < epsilon:
            return self.action_rng.randrange(self.action_dim)

        with torch.no_grad():
            state_t = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            q_values = self.online_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        self.buffer.add(state, action, reward, next_state, terminated)

    def train_step(self) -> Optional[float]:
        if len(self.buffer) < self.min_buffer_size:
            return None

        states_np, actions_np, rewards_np, next_states_np, dones_np = (
            self.buffer.sample(self.batch_size)
        )

        states = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions_np, dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(
            next_states_np, dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(dones_np, dtype=torch.float32, device=self.device)

        q_values = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + self.gamma * (1.0 - dones) * next_q

        loss = F.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        self.update_steps += 1
        if self.update_steps % self.target_update_freq == 0:
            self.sync_target_network()

        return float(loss.item())

    def save(self, path: str | Path, extra: Optional[Dict[str, object]] = None) -> None:
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, object] = {
            "online_state_dict": self.online_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "update_steps": self.update_steps,
            "config": {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "hidden_dim": self.hidden_dim,
                "arch": self.arch,
                "lr": self.lr,
                "gamma": self.gamma,
            },
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, filepath)

    def load(self, path: str | Path, load_optimizer: bool = True) -> Dict[str, object]:
        payload = torch.load(path, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(payload["online_state_dict"])
        self.target_net.load_state_dict(payload["target_state_dict"])
        if load_optimizer and "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.update_steps = int(payload.get("update_steps", 0))
        return payload

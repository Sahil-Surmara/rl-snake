from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from snake_env import (
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STRAIGHT,
    EAST,
    NORTH,
    SOUTH,
    WEST,
    SnakeEnv,
)

# Number of 90-degree CCW rotations needed to align snake heading to NORTH (UP)
HEADING_ROT_K = {
    NORTH: 0,
    EAST: 1,
    SOUTH: 2,
    WEST: 3,
}


def get_egocentric_grid_obs(env: SnakeEnv) -> np.ndarray:
    """
    Returns a (4, H, W) float32 grid tensor rotated so the snake ALWAYS faces UP (NORTH):
      Ch 0: Head (1.0)
      Ch 1: Body gradient (1.0 near neck -> 0.15 at tail)
      Ch 2: Food (1.0)
      Ch 3: Hunger ratio broadcast across board
    """
    raw = env.get_grid_obs()  # (4, H, W)
    k = HEADING_ROT_K[env.direction]
    if k == 0:
        return raw
    return np.ascontiguousarray(np.rot90(raw, k=k, axes=(1, 2)))


def get_action_mask(env: SnakeEnv) -> np.ndarray:
    """
    Returns a bool mask of shape (3,) for [LEFT, STRAIGHT, RIGHT].
    True = safe 1-step move; False = immediate collision.
    If all 3 moves collide (dead end), returns all True so the episode terminates cleanly.
    """
    hx, hy = env.snake[0]
    mask = np.zeros(3, dtype=np.bool_)
    for action in (ACTION_LEFT, ACTION_STRAIGHT, ACTION_RIGHT):
        dx, dy = SnakeEnv._turn(env.direction, action)
        nxt = (hx + dx, hy + dy)
        eats = env.food is not None and nxt == env.food
        if not env._would_collide(nxt, eats=eats):
            mask[action] = True

    if not mask.any():
        mask[:] = True
    return mask


class VecSnakeEnv:
    """Runs N SnakeEnv instances simultaneously in lockstep for batched GPU inference."""

    def __init__(
        self,
        num_envs: int,
        grid_size: int = 12,
        starvation_multiplier: int = 6,
        starvation_min: int = 160,
        step_penalty: float = -0.002,
        base_seed: int = 100_000,
    ) -> None:
        self.num_envs = num_envs
        self.grid_size = grid_size
        self.envs = [
            SnakeEnv(
                grid_size=grid_size,
                starvation_multiplier=starvation_multiplier,
                starvation_min=starvation_min,
                feature_mode="basic",
                step_penalty=step_penalty,
            )
            for _ in range(num_envs)
        ]
        self._next_seed = base_seed

    def _alloc_seed(self) -> int:
        s = self._next_seed
        self._next_seed += 1
        return s

    def reset_all(self) -> Tuple[np.ndarray, np.ndarray]:
        obs_batch = np.zeros(
            (self.num_envs, 4, self.grid_size, self.grid_size), dtype=np.float32
        )
        mask_batch = np.zeros((self.num_envs, 3), dtype=np.bool_)
        for i, env in enumerate(self.envs):
            env.reset(seed=self._alloc_seed())
            obs_batch[i] = get_egocentric_grid_obs(env)
            mask_batch[i] = get_action_mask(env)
        return obs_batch, mask_batch

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, object]]]:
        obs_batch = np.zeros(
            (self.num_envs, 4, self.grid_size, self.grid_size), dtype=np.float32
        )
        mask_batch = np.zeros((self.num_envs, 3), dtype=np.bool_)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.float32)
        finished_infos: List[Dict[str, object]] = []

        for i, env in enumerate(self.envs):
            _, reward, terminated, truncated, info = env.step(int(actions[i]))
            rewards[i] = float(reward)
            done = terminated or truncated
            dones[i] = 1.0 if done else 0.0

            if done:
                finished_infos.append(info)
                env.reset(seed=self._alloc_seed())

            obs_batch[i] = get_egocentric_grid_obs(env)
            mask_batch[i] = get_action_mask(env)

        return obs_batch, mask_batch, rewards, dones, finished_infos


class VisionCNNPolicy(nn.Module):
    """
    Model 4 v1: Full-board Actor-Critic CNN with AdaptiveAvgPool2d((4, 4)).
    Works on any board size (12x12, 16x16, 20x20).
    """

    model_type = "vision_cnn_ppo"

    def __init__(
        self, in_channels: int = 4, action_dim: int = 3, hidden_dim: int = 256
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4, hidden_dim),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(
        self, x: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(x)
        feat = feat.reshape(feat.size(0), -1)
        h = self.fc(feat)
        logits = self.actor(h)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        value = self.critic(h).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x, action_mask=action_mask)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


class _ResBlock(nn.Module):
    """Lightweight 2-layer residual block preserving exact HxW cell resolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.leaky_relu(self.conv1(x), 0.01)
        out = self.conv2(out)
        return F.leaky_relu(x + out, 0.01)


class SharpVisionCNNPolicy(nn.Module):
    """
    Model 4 v2: Zero-pooling Residual CNN preserving full 1-cell spatial resolution.
    5 conv layers give an 11x11 receptive field on 12x12 boards without blurring 1-cell gaps.
    """

    model_type = "sharp_vision_cnn_ppo"

    def __init__(
        self,
        grid_size: int = 12,
        in_channels: int = 4,
        action_dim: int = 3,
        conv_channels: int = 32,
        bottleneck_channels: int = 16,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.in_channels = in_channels
        self.action_dim = action_dim
        self.conv_channels = conv_channels
        self.bottleneck_channels = bottleneck_channels
        self.hidden_dim = hidden_dim

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, conv_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            _ResBlock(conv_channels),
            _ResBlock(conv_channels),
            nn.Conv2d(conv_channels, bottleneck_channels, kernel_size=1),
            nn.LeakyReLU(0.01, inplace=True),
        )
        flat_dim = bottleneck_channels * grid_size * grid_size
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(
        self, x: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(x)
        feat = feat.reshape(feat.size(0), -1)
        h = self.fc(feat)
        logits = self.actor(h)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        value = self.critic(h).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x, action_mask=action_mask)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def save_ppo_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(model, SharpVisionCNNPolicy):
        cfg = {
            "model_type": model.model_type,
            "grid_size": model.grid_size,
            "in_channels": model.in_channels,
            "action_dim": model.action_dim,
            "conv_channels": model.conv_channels,
            "bottleneck_channels": model.bottleneck_channels,
            "hidden_dim": model.hidden_dim,
        }
    elif isinstance(model, VisionCNNPolicy):
        cfg = {
            "model_type": model.model_type,
            "in_channels": model.in_channels,
            "action_dim": model.action_dim,
            "hidden_dim": model.hidden_dim,
        }
    else:
        raise TypeError(f"Unsupported PPO model class: {type(model).__name__}")

    payload: Dict[str, object] = {
        "model_state_dict": model.state_dict(),
        "config": cfg,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        payload["extra"] = extra
    torch.save(payload, filepath)


def load_ppo_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> Tuple[nn.Module, Dict[str, object]]:
    dev = torch.device(device)
    payload = torch.load(path, map_location=dev, weights_only=True)
    cfg = payload["config"]
    mtype = cfg.get("model_type", "vision_cnn_ppo")

    if mtype == "sharp_vision_cnn_ppo":
        model: nn.Module = SharpVisionCNNPolicy(
            grid_size=int(cfg["grid_size"]),
            in_channels=int(cfg["in_channels"]),
            action_dim=int(cfg["action_dim"]),
            conv_channels=int(cfg["conv_channels"]),
            bottleneck_channels=int(cfg["bottleneck_channels"]),
            hidden_dim=int(cfg["hidden_dim"]),
        ).to(dev)
    elif mtype == "vision_cnn_ppo":
        model = VisionCNNPolicy(
            in_channels=int(cfg["in_channels"]),
            action_dim=int(cfg["action_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
        ).to(dev)
    else:
        raise ValueError(f"Unknown PPO model_type: {mtype}")

    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload

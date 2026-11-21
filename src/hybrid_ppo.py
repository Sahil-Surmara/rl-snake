from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from ppo_cnn import get_action_mask, get_egocentric_grid_obs, select_device
from snake_env import SnakeEnv


class _HybridResBlock(nn.Module):
    """Residual 3x3 conv block preserving full 1-cell board resolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.leaky_relu(self.conv1(x), 0.01)
        out = self.conv2(out)
        return F.leaky_relu(x + out, 0.01)


class VecHybridSnakeEnv:
    """
    Runs N SnakeEnv(feature_mode='maze') instances in lockstep, returning BOTH:
      - Egocentric 4-channel 2D board grid: (N, 4, H, W)
      - 25-feature Spatial + Maze vector:   (N, 25)
      - 1-step collision action mask:       (N, 3)
    Reuses env.step()'s returned state vector so BFS flood-fills never run twice per tick.
    """

    def __init__(
        self,
        num_envs: int,
        grid_size: int = 12,
        starvation_multiplier: int = 6,
        starvation_min: int = 160,
        step_penalty: float = -0.002,
        base_seed: int = 300_000,
    ) -> None:
        self.num_envs = num_envs
        self.grid_size = grid_size
        self.vec_dim = 25
        self.envs = [
            SnakeEnv(
                grid_size=grid_size,
                starvation_multiplier=starvation_multiplier,
                starvation_min=starvation_min,
                feature_mode="maze",
                step_penalty=step_penalty,
            )
            for _ in range(num_envs)
        ]
        self._next_seed = base_seed

    def _alloc_seed(self) -> int:
        s = self._next_seed
        self._next_seed += 1
        return s

    def reset_all(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        grid_batch = np.zeros(
            (self.num_envs, 4, self.grid_size, self.grid_size), dtype=np.float32
        )
        vec_batch = np.zeros((self.num_envs, self.vec_dim), dtype=np.float32)
        mask_batch = np.zeros((self.num_envs, 3), dtype=np.bool_)

        for i, env in enumerate(self.envs):
            vec_state, _ = env.reset(seed=self._alloc_seed())
            grid_batch[i] = get_egocentric_grid_obs(env)
            vec_batch[i] = vec_state
            mask_batch[i] = get_action_mask(env)

        return grid_batch, vec_batch, mask_batch

    def step(
        self, actions: np.ndarray
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        List[Dict[str, object]],
    ]:
        grid_batch = np.zeros(
            (self.num_envs, 4, self.grid_size, self.grid_size), dtype=np.float32
        )
        vec_batch = np.zeros((self.num_envs, self.vec_dim), dtype=np.float32)
        mask_batch = np.zeros((self.num_envs, 3), dtype=np.bool_)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.float32)
        finished_infos: List[Dict[str, object]] = []

        for i, env in enumerate(self.envs):
            next_vec, reward, terminated, truncated, info = env.step(int(actions[i]))
            rewards[i] = float(reward)
            done = terminated or truncated
            dones[i] = 1.0 if done else 0.0

            if done:
                finished_infos.append(info)
                next_vec, _ = env.reset(seed=self._alloc_seed())

            grid_batch[i] = get_egocentric_grid_obs(env)
            vec_batch[i] = next_vec
            mask_batch[i] = get_action_mask(env)

        return grid_batch, vec_batch, mask_batch, rewards, dones, finished_infos


class HybridVisionMazePolicy(nn.Module):
    """
    Model 5: Dual-Branch Vision CNN + Maze-Spatial MLP Actor-Critic Policy.
      - Branch 1 (Vision): Sharp zero-pooling ResNet on (4, H, W) egocentric board
      - Branch 2 (Maze):   2-layer MLP on 25 exact flood-fill + BFS maze features
      - Fusion:            LayerNorm per branch -> Concat -> Fusion FC -> Actor + Critic
    """

    model_type = "hybrid_vision_maze_ppo"

    def __init__(
        self,
        grid_size: int = 12,
        in_channels: int = 4,
        vec_dim: int = 25,
        action_dim: int = 3,
        conv_channels: int = 32,
        bottleneck_channels: int = 12,
        vision_embed_dim: int = 192,
        vec_embed_dim: int = 128,
        fusion_dim: int = 256,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.in_channels = in_channels
        self.vec_dim = vec_dim
        self.action_dim = action_dim
        self.conv_channels = conv_channels
        self.bottleneck_channels = bottleneck_channels
        self.vision_embed_dim = vision_embed_dim
        self.vec_embed_dim = vec_embed_dim
        self.fusion_dim = fusion_dim

        # Branch 1: Full-resolution egocentric board vision
        self.vision_conv = nn.Sequential(
            nn.Conv2d(in_channels, conv_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            _HybridResBlock(conv_channels),
            _HybridResBlock(conv_channels),
            nn.Conv2d(conv_channels, bottleneck_channels, kernel_size=1),
            nn.LeakyReLU(0.01, inplace=True),
        )
        flat_dim = bottleneck_channels * grid_size * grid_size
        self.vision_fc = nn.Sequential(
            nn.Linear(flat_dim, vision_embed_dim),
            nn.LayerNorm(vision_embed_dim),
            nn.LeakyReLU(0.01, inplace=True),
        )

        # Branch 2: 25 engineered flood-fill + maze-distance sensors
        self.vec_mlp = nn.Sequential(
            nn.Linear(vec_dim, vec_embed_dim),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(vec_embed_dim, vec_embed_dim),
            nn.LayerNorm(vec_embed_dim),
            nn.LeakyReLU(0.01, inplace=True),
        )

        # Dual-branch fusion + Actor/Critic heads
        self.fusion = nn.Sequential(
            nn.Linear(vision_embed_dim + vec_embed_dim, fusion_dim),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.actor = nn.Linear(fusion_dim, action_dim)
        self.critic = nn.Linear(fusion_dim, 1)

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
        self,
        grid_x: torch.Tensor,
        vec_x: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_feat = self.vision_conv(grid_x)
        v_feat = v_feat.reshape(v_feat.size(0), -1)
        v_emb = self.vision_fc(v_feat)

        m_emb = self.vec_mlp(vec_x)

        fused = self.fusion(torch.cat([v_emb, m_emb], dim=-1))
        logits = self.actor(fused)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        value = self.critic(fused).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self,
        grid_x: torch.Tensor,
        vec_x: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(grid_x, vec_x, action_mask=action_mask)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


def save_hybrid_checkpoint(
    path: str | Path,
    model: HybridVisionMazePolicy,
    optimizer: Optional[torch.optim.Optimizer] = None,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "model_state_dict": model.state_dict(),
        "config": {
            "model_type": model.model_type,
            "grid_size": model.grid_size,
            "in_channels": model.in_channels,
            "vec_dim": model.vec_dim,
            "action_dim": model.action_dim,
            "conv_channels": model.conv_channels,
            "bottleneck_channels": model.bottleneck_channels,
            "vision_embed_dim": model.vision_embed_dim,
            "vec_embed_dim": model.vec_embed_dim,
            "fusion_dim": model.fusion_dim,
        },
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        payload["extra"] = extra
    torch.save(payload, filepath)


def load_hybrid_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> Tuple[HybridVisionMazePolicy, Dict[str, object]]:
    dev = torch.device(device)
    payload = torch.load(path, map_location=dev, weights_only=True)
    cfg = payload["config"]
    model = HybridVisionMazePolicy(
        grid_size=int(cfg["grid_size"]),
        in_channels=int(cfg["in_channels"]),
        vec_dim=int(cfg["vec_dim"]),
        action_dim=int(cfg["action_dim"]),
        conv_channels=int(cfg["conv_channels"]),
        bottleneck_channels=int(cfg["bottleneck_channels"]),
        vision_embed_dim=int(cfg["vision_embed_dim"]),
        vec_embed_dim=int(cfg["vec_embed_dim"]),
        fusion_dim=int(cfg["fusion_dim"]),
    ).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload

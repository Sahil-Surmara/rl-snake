from collections import deque
import numpy as np
import torch

from ppo_cnn import (
    SharpVisionCNNPolicy,
    VecSnakeEnv,
    VisionCNNPolicy,
    get_action_mask,
    get_egocentric_grid_obs,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from snake_env import EAST, NORTH, SOUTH, WEST, SnakeEnv
from train_ppo_v2 import masked_label_smoothed_ce


def test_egocentric_grid_rotation_aligns_food_ahead():
    """Regardless of heading, food directly ahead of head must appear above head (smaller y)."""
    cases = [
        (NORTH, (5, 3)),
        (EAST, (7, 5)),
        (SOUTH, (5, 7)),
        (WEST, (3, 5)),
    ]
    for direction, food_pos in cases:
        env = SnakeEnv(grid_size=12)
        env.reset(seed=0)
        env.snake = deque([(5, 5), (5, 6), (5, 7)])
        env.occupied = set(env.snake)
        env.direction = direction
        env.food = food_pos

        obs = get_egocentric_grid_obs(env)
        assert obs.shape == (4, 12, 12)
        hy, hx = np.argwhere(obs[0] == 1.0)[0]
        fy, fx = np.argwhere(obs[2] == 1.0)[0]
        assert fx == hx
        assert fy == hy - 2


def test_action_mask_respects_vacating_tail_and_dead_end_fallback():
    env = SnakeEnv(grid_size=6)
    env.reset(seed=0)
    env.snake = deque([(2, 2), (3, 2), (3, 3), (2, 3)])
    env.occupied = set(env.snake)
    env.direction = WEST
    env.food = (0, 0)

    mask = get_action_mask(env)
    assert mask.tolist() == [True, True, True]

    env.snake = deque([(0, 0), (1, 0), (1, 1), (0, 1), (0, 2)])
    env.occupied = set(env.snake)
    mask_dead = get_action_mask(env)
    assert mask_dead.tolist() == [True, True, True]


def test_vision_cnn_works_on_12x12_and_20x20_and_saves_cleanly(tmp_path):
    model = VisionCNNPolicy(in_channels=4, action_dim=3, hidden_dim=128)
    for g in (12, 20):
        x = torch.randn(4, 4, g, g)
        mask = torch.tensor([[True, False, True]] * 4)
        action, logp, ent, val = model.get_action_and_value(x, action_mask=mask)
        assert action.shape == (4,)
        assert torch.all(action != 1)
        assert logp.shape == (4,) and torch.isfinite(logp).all()
        assert ent.shape == (4,) and torch.isfinite(ent).all()
        assert val.shape == (4,) and torch.isfinite(val).all()

    ckpt = tmp_path / "cnn_test.pth"
    save_ppo_checkpoint(ckpt, model, extra={"val_mean": 55.0})
    loaded, payload = load_ppo_checkpoint(ckpt, device="cpu")
    assert payload["extra"]["val_mean"] == 55.0
    probe = torch.randn(2, 4, 12, 12)
    with torch.no_grad():
        l1, v1 = model(probe)
        l2, v2 = loaded(probe)
    assert torch.allclose(l1, l2)
    assert torch.allclose(v1, v2)


def test_sharp_vision_cnn_masking_and_checkpoint_roundtrip(tmp_path):
    model = SharpVisionCNNPolicy(
        grid_size=12, in_channels=4, action_dim=3, conv_channels=16, bottleneck_channels=8, hidden_dim=64
    )
    x = torch.randn(4, 4, 12, 12)
    mask = torch.tensor([[False, True, True]] * 4)
    action, logp, ent, val = model.get_action_and_value(x, action_mask=mask)
    assert action.shape == (4,)
    assert torch.all(action != 0)
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all() and torch.isfinite(val).all()

    ckpt = tmp_path / "sharp_cnn_test.pth"
    save_ppo_checkpoint(ckpt, model, extra={"stage": "stage1_bc"})
    loaded, payload = load_ppo_checkpoint(ckpt, device="cpu")
    assert isinstance(loaded, SharpVisionCNNPolicy)
    assert payload["extra"]["stage"] == "stage1_bc"

    with torch.no_grad():
        l1, v1 = model(x, action_mask=mask)
        l2, v2 = loaded(x, action_mask=mask)
    assert torch.allclose(l1, l2)
    assert torch.allclose(v1, v2)


def test_masked_label_smoothed_ce_ignores_invalid_actions():
    """Masked (-1e9) logits must never cause NaN or huge loss under label smoothing."""
    logits = torch.tensor(
        [
            [2.0, 0.5, -1e9],   # 2 valid actions
            [-1e9, 1.5, -1e9],  # 1 valid action (no smoothing possible)
            [0.2, 1.0, 0.5],    # all 3 valid
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([0, 1, 1], dtype=torch.int64)
    mask = torch.tensor(
        [
            [True, True, False],
            [False, True, False],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    loss = masked_label_smoothed_ce(logits, targets, mask, smoothing=0.08)
    assert torch.isfinite(loss)
    assert loss.item() < 2.0
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 2].item() == 0.0
    assert logits.grad[1, 0].item() == 0.0


def test_vec_snake_env_steps_parallel():
    vec = VecSnakeEnv(num_envs=8, grid_size=8)
    obs, mask = vec.reset_all()
    assert obs.shape == (8, 4, 8, 8)
    assert mask.shape == (8, 3)

    actions = np.ones(8, dtype=np.int64)
    obs2, mask2, rew, done, _ = vec.step(actions)
    assert obs2.shape == (8, 4, 8, 8)
    assert mask2.shape == (8, 3)
    assert rew.shape == (8,)
    assert done.shape == (8,)

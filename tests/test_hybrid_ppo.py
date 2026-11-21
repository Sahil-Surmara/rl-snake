import numpy as np
import torch

from hybrid_ppo import (
    HybridVisionMazePolicy,
    VecHybridSnakeEnv,
    load_hybrid_checkpoint,
    save_hybrid_checkpoint,
)


def test_vec_hybrid_env_shapes_and_stepping():
    vec = VecHybridSnakeEnv(num_envs=6, grid_size=12)
    grid, feat, mask = vec.reset_all()
    assert grid.shape == (6, 4, 12, 12)
    assert feat.shape == (6, 25)
    assert mask.shape == (6, 3)
    assert np.all(np.isfinite(grid))
    assert np.all(np.isfinite(feat))

    actions = np.ones(6, dtype=np.int64)
    grid2, feat2, mask2, rew, done, _ = vec.step(actions)
    assert grid2.shape == (6, 4, 12, 12)
    assert feat2.shape == (6, 25)
    assert mask2.shape == (6, 3)
    assert rew.shape == (6,)
    assert done.shape == (6,)


def test_hybrid_policy_masking_dual_branch_grads_and_checkpoint(tmp_path):
    model = HybridVisionMazePolicy(
        grid_size=12,
        conv_channels=16,
        bottleneck_channels=8,
        vision_embed_dim=64,
        vec_embed_dim=64,
        fusion_dim=64,
    )
    grid = torch.randn(4, 4, 12, 12)
    feat = torch.randn(4, 25)
    mask = torch.tensor([[True, False, True]] * 4, dtype=torch.bool)

    action, logp, ent, val = model.get_action_and_value(grid, feat, action_mask=mask)
    assert action.shape == (4,)
    assert torch.all(action != 1)
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all() and torch.isfinite(val).all()

    # Verify gradients flow through BOTH Vision CNN and Maze MLP branches
    loss = -logp.mean() + 0.5 * (val ** 2).mean()
    loss.backward()
    vision_grad = model.vision_conv[0].weight.grad
    vec_grad = model.vec_mlp[0].weight.grad
    assert vision_grad is not None and vision_grad.abs().sum().item() > 0.0
    assert vec_grad is not None and vec_grad.abs().sum().item() > 0.0

    ckpt = tmp_path / "hybrid_test.pth"
    save_hybrid_checkpoint(ckpt, model, extra={"val_mean": 112.5})
    loaded, payload = load_hybrid_checkpoint(ckpt, device="cpu")
    assert payload["extra"]["val_mean"] == 112.5

    model.eval()
    with torch.no_grad():
        l1, v1 = model(grid, feat, action_mask=mask)
        l2, v2 = loaded(grid, feat, action_mask=mask)
    assert torch.allclose(l1, l2)
    assert torch.allclose(v1, v2)

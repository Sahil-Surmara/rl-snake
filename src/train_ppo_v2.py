from __future__ import annotations

import argparse
from collections import deque
import copy
import csv
import json
from pathlib import Path
import statistics
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dqn_agent import DoubleDQNAgent
from ppo_cnn import (
    SharpVisionCNNPolicy,
    VecSnakeEnv,
    get_action_mask,
    get_egocentric_grid_obs,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    select_device,
)
from snake_env import SnakeEnv
from train_ppo import VAL_SEEDS, evaluate_ppo_batched


def masked_label_smoothed_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    smoothing: float = 0.0,
) -> torch.Tensor:
    """
    Cross-entropy with label smoothing distributed strictly across valid (unmasked) actions.
    Prevents NaN / loss explosion from placing mass on masked (-1e9) logits.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    if smoothing <= 0.0:
        return F.nll_loss(log_probs, targets)

    num_classes = logits.size(-1)
    valid_counts = mask.sum(dim=-1, keepdim=True).to(logits.dtype)
    can_smooth = (valid_counts > 1.0).to(logits.dtype)
    eff_smooth = smoothing * can_smooth

    denom = (valid_counts - 1.0).clamp(min=1.0)
    other_prob = (eff_smooth / denom) * mask.to(logits.dtype)

    one_hot = F.one_hot(targets, num_classes=num_classes).to(logits.dtype)
    soft_targets = other_prob * (1.0 - one_hot) + (1.0 - eff_smooth) * one_hot

    per_class = torch.where(
        mask, -soft_targets * log_probs, torch.zeros_like(log_probs)
    )
    return per_class.sum(dim=-1).mean()


def load_teacher_dqn(ckpt_path: Path) -> Tuple[DoubleDQNAgent, str, int]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    extra = payload.get("extra", {})

    state_dim = int(cfg["state_dim"])
    hidden_dim = int(cfg["hidden_dim"])
    arch = str(cfg.get("arch", extra.get("arch", "mlp")))
    grid_size = int(extra.get("grid_size", 12))
    feature_mode = str(
        extra.get("feature_mode", "maze" if state_dim == 25 else "spatial")
    )

    teacher = DoubleDQNAgent(
        state_dim=state_dim,
        action_dim=int(cfg["action_dim"]),
        hidden_dim=hidden_dim,
        arch=arch,
        device="cpu",
    )
    teacher.online_net.load_state_dict(payload["online_state_dict"])
    teacher.online_net.eval()
    return teacher, feature_mode, grid_size


def collect_teacher_dataset(
    teacher_ckpt: Path,
    max_episodes: int,
    max_samples: int,
    frame_stride: int,
    gamma: float,
    step_penalty: float,
    starvation_mult: int,
    starvation_min: int,
    seed_start: int = 500_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Stage 1 Data Collection ("Rocket Booster"):
    Runs Model 3 teacher on disjoint training seeds, strips fatal/starvation frames,
    and subsamples by frame_stride so samples span hundreds of distinct games.
    """
    t0 = time.perf_counter()
    teacher, feature_mode, grid_size = load_teacher_dqn(teacher_ckpt)
    env = SnakeEnv(
        grid_size=grid_size,
        feature_mode=feature_mode,
        starvation_multiplier=starvation_mult,
        starvation_min=starvation_min,
        step_penalty=step_penalty,
    )
    rng = np.random.default_rng(seed_start)
    stride = max(1, int(frame_stride))

    all_obs: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []
    all_actions: List[int] = []
    all_returns: List[float] = []
    all_ep_ids: List[int] = []
    teacher_scores: List[int] = []
    dropped_frames = 0

    for ep_idx in range(max_episodes):
        if len(all_actions) >= max_samples:
            break

        state, _ = env.reset(seed=seed_start + ep_idx)
        ep_obs: List[np.ndarray] = []
        ep_masks: List[np.ndarray] = []
        ep_actions: List[int] = []
        ep_rewards: List[float] = []

        reason = "alive"
        steps_since_food_end = 0

        while not env.done:
            grid_obs = get_egocentric_grid_obs(env)
            mask = get_action_mask(env)
            action = teacher.select_action(state, epsilon=0.0)

            next_state, reward, terminated, truncated, info = env.step(action)
            ep_obs.append(grid_obs)
            ep_masks.append(mask)
            ep_actions.append(action)
            ep_rewards.append(float(reward))

            state = next_state
            if terminated or truncated:
                reason = str(info["reason"])
                steps_since_food_end = int(info["steps_since_food"])
                teacher_scores.append(int(info["score"]))

        keep_len = len(ep_actions)
        if reason == "collision":
            keep_len = max(0, keep_len - 1)
        elif reason == "starvation":
            keep_len = max(0, keep_len - steps_since_food_end)
        dropped_frames += len(ep_actions) - keep_len

        if keep_len == 0:
            continue

        ep_ret = [0.0] * keep_len
        running_g = 0.0
        for t in reversed(range(keep_len)):
            running_g = ep_rewards[t] + gamma * running_g
            ep_ret[t] = running_g

        # Random starting phase avoids even/odd parity bias when subsampling
        phase = int(rng.integers(0, stride))
        for t in range(phase, keep_len, stride):
            if not ep_masks[t][ep_actions[t]]:
                dropped_frames += 1
                continue
            all_obs.append(ep_obs[t])
            all_masks.append(ep_masks[t])
            all_actions.append(ep_actions[t])
            all_returns.append(ep_ret[t])
            all_ep_ids.append(ep_idx)
            if len(all_actions) >= max_samples:
                break

    obs_arr = np.asarray(all_obs, dtype=np.float32)
    mask_arr = np.asarray(all_masks, dtype=np.bool_)
    act_arr = np.asarray(all_actions, dtype=np.int64)
    ret_arr = np.asarray(all_returns, dtype=np.float32)
    ep_id_arr = np.asarray(all_ep_ids, dtype=np.int64)

    stats = {
        "teacher_ckpt": str(teacher_ckpt),
        "episodes_played": len(teacher_scores),
        "frame_stride": stride,
        "teacher_mean_score": round(statistics.mean(teacher_scores), 2) if teacher_scores else 0.0,
        "kept_samples": int(len(act_arr)),
        "dropped_samples": int(dropped_frames),
        "collect_sec": round(time.perf_counter() - t0, 2),
    }
    return obs_arr, mask_arr, act_arr, ret_arr, ep_id_arr, stats


def pretrain_bc(
    model: SharpVisionCNNPolicy,
    obs_arr: np.ndarray,
    mask_arr: np.ndarray,
    act_arr: np.ndarray,
    ret_arr: np.ndarray,
    ep_id_arr: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    mirror_aug: bool,
    seed: int,
) -> Dict[str, float]:
    """
    Stage 1 Supervised Distillation with:
      - Episode-level train/val split (honest overfitting detection)
      - Optional horizontal mirror augmentation (exact left-right symmetry)
      - Mask-aware label smoothing (keeps logits calibrated & PPO entropy healthy)
      - Automatic restore of the lowest Val CE checkpoint (early stopping)
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    unique_eps = np.unique(ep_id_arr)
    if len(unique_eps) >= 10:
        val_ep_cnt = max(1, int(round(0.10 * len(unique_eps))))
        val_ep_set = set(unique_eps[-val_ep_cnt:].tolist())
        is_val = np.isin(ep_id_arr, list(val_ep_set))
        val_idx = np.where(is_val)[0]
        train_idx = np.where(~is_val)[0]
    else:
        perm = rng.permutation(len(act_arr))
        val_n = max(1, int(0.10 * len(act_arr)))
        val_idx = perm[:val_n]
        train_idx = perm[val_n:]

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.1
    )

    best_val_ce = float("inf")
    best_val_acc = 0.0
    best_epoch = 1
    best_state_dict = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_idx)
        tr_ce_losses = []
        tr_v_losses = []

        for start in range(0, len(train_idx), batch_size):
            b_idx = train_idx[start : start + batch_size]
            b_obs = torch.as_tensor(obs_arr[b_idx], dtype=torch.float32, device=device)
            b_mask = torch.as_tensor(mask_arr[b_idx], dtype=torch.bool, device=device)
            b_act = torch.as_tensor(act_arr[b_idx], dtype=torch.int64, device=device)
            b_ret = torch.as_tensor(ret_arr[b_idx], dtype=torch.float32, device=device)

            if mirror_aug:
                flip = torch.rand(b_obs.size(0), device=device) < 0.5
                if flip.any():
                    b_obs[flip] = torch.flip(b_obs[flip], dims=[-1])
                    b_mask[flip] = b_mask[flip][:, [2, 1, 0]]
                    # 0 (LEFT) <-> 2 (RIGHT), 1 (STRAIGHT) -> 1
                    b_act[flip] = 2 - b_act[flip]

            logits, vals = model(b_obs, action_mask=b_mask)
            ce_loss = masked_label_smoothed_ce(
                logits, b_act, b_mask, smoothing=label_smoothing
            )
            v_loss = F.smooth_l1_loss(vals, b_ret)
            loss = ce_loss + 0.25 * v_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_ce_losses.append(float(ce_loss.item()))
            tr_v_losses.append(float(v_loss.item()))

        scheduler.step()

        # Evaluate on unseen teacher episodes (unsmoothed true CE + accuracy + avg entropy)
        model.eval()
        correct = 0
        val_losses = []
        val_entropies = []
        with torch.no_grad():
            for start in range(0, len(val_idx), batch_size):
                b_idx = val_idx[start : start + batch_size]
                b_obs = torch.as_tensor(obs_arr[b_idx], dtype=torch.float32, device=device)
                b_mask = torch.as_tensor(mask_arr[b_idx], dtype=torch.bool, device=device)
                b_act = torch.as_tensor(act_arr[b_idx], dtype=torch.int64, device=device)
                logits, _ = model(b_obs, action_mask=b_mask)
                val_losses.append(float(F.cross_entropy(logits, b_act).item()))
                correct += int((logits.argmax(dim=-1) == b_act).sum().item())

                probs = F.softmax(logits, dim=-1)
                log_p = F.log_softmax(logits, dim=-1)
                ent = -torch.where(b_mask, probs * log_p, torch.zeros_like(log_p)).sum(dim=-1)
                val_entropies.append(float(ent.mean().item()))

        val_acc = 100.0 * correct / len(val_idx)
        val_ce = statistics.mean(val_losses)
        val_ent = statistics.mean(val_entropies)

        marker = ""
        if val_ce < best_val_ce:
            best_val_ce = val_ce
            best_val_acc = val_acc
            best_epoch = ep
            best_state_dict = copy.deepcopy(model.state_dict())
            marker = "  <-- BEST BC"

        print(
            f"  [BC Epoch {ep:>2d}/{epochs}] "
            f"Train Loss: {statistics.mean(tr_ce_losses):.4f} | "
            f"Val CE: {val_ce:.4f} | "
            f"Val Acc: {val_acc:>5.2f}% | "
            f"Val Ent: {val_ent:.3f} | "
            f"Critic: {statistics.mean(tr_v_losses):.4f}{marker}"
        )

    # Restore best-generalizing BC checkpoint before handing off to Stage 2 PPO
    model.load_state_dict(best_state_dict)
    print(f"  Restored best BC weights from Epoch {best_epoch} (Val CE: {best_val_ce:.4f}, Acc: {best_val_acc:.2f}%).")

    return {
        "bc_epochs": epochs,
        "bc_best_epoch": best_epoch,
        "bc_val_acc_pct": round(best_val_acc, 2),
        "bc_val_ce_loss": round(best_val_ce, 4),
        "bc_label_smoothing": label_smoothing,
        "bc_mirror_aug": mirror_aug,
        "bc_train_sec": round(time.perf_counter() - t0, 2),
    }


def save_v2_plots(
    run_dir: Path,
    update_rows: List[Dict[str, float]],
    val_rows: List[Dict[str, float]],
    run_name: str,
) -> Path:
    steps = [r["total_steps"] / 1e6 for r in update_rows]
    ma_scores = [r["train_ma100"] for r in update_rows]
    entropies = [r["entropy"] for r in update_rows]
    losses = [r["total_loss"] for r in update_rows]

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    fig.suptitle(
        f"Model 4 Booster -> Sharp Pure-Vision PPO — {run_name}",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0]
    if steps:
        ax.plot(steps, ma_scores, color="#1F4E79", linewidth=2.0, label="Train 100-ep MA (Stage 2 PPO)")
    if val_rows:
        v_steps = [r["total_steps"] / 1e6 for r in val_rows]
        v_means = [r["val_mean"] for r in val_rows]
        ax.plot(
            v_steps,
            v_means,
            color="#E45756",
            marker="o",
            linewidth=2.3,
            markersize=4.5,
            label="Val mean (0.00M = Right after Stage 1 Booster)",
        )
    ax.axhline(35.69, color="#F58518", linestyle="--", linewidth=1.2, label="BFS baseline (35.7)")
    ax.axhline(67.62, color="#7B1FA2", linestyle="-.", linewidth=1.2, label="Model 4 v1 Scratch (67.6)")
    ax.axhline(70.15, color="#00897B", linestyle="--", linewidth=1.3, label="Model 4 v2 Overfit-BC (70.2)")
    ax.axhline(100.80, color="#2E7D32", linestyle=":", linewidth=1.5, label="Model 3 Teacher Val (100.8)")
    ax.set_ylabel("Score (Apples)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.2)

    ax = axes[1]
    if steps:
        ax.plot(steps, losses, color="#72B7B2", linewidth=1.4)
    ax.set_ylabel("PPO Loss")
    ax.grid(alpha=0.25)

    ax = axes[2]
    if steps:
        ax.plot(steps, entropies, color="#54A24B", linewidth=1.8)
    ax.set_ylabel("Policy Entropy")
    ax.set_xlabel("Stage 2 PPO Environment Steps (Millions)")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path = run_dir / "training_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _set_critic_only_grad(model: SharpVisionCNNPolicy, critic_only: bool) -> None:
    for name, p in model.named_parameters():
        if critic_only:
            p.requires_grad = name.startswith("critic.")
        else:
            p.requires_grad = True


def train_v2(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_dir = Path("runs") / args.name
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = SharpVisionCNNPolicy(
        grid_size=args.grid_size,
        in_channels=4,
        action_dim=3,
        conv_channels=args.conv_channels,
        bottleneck_channels=args.bottleneck_channels,
        hidden_dim=args.hidden_dim,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    t_overall = time.perf_counter()

    print(f"Starting Model 4 Booster Run '{args.name}' -> {run_dir}/")
    print(
        f"Device: {device} | Arch: SharpResNetCNN (zero pooling) | Params: {param_count:,} | "
        f"Stride: {args.bc_frame_stride} | MirrorAug: {args.bc_mirror_aug} | "
        f"Smooth: {args.bc_label_smoothing} | Teacher: {args.teacher_ckpt}\n"
    )

    # =========================================================================
    # STAGE 1: ROCKET BOOSTER (Diverse, Calibrated Policy Distillation)
    # =========================================================================
    print("========== STAGE 1: ROCKET BOOSTER (Distillation from Model 3) ==========")
    obs_arr, mask_arr, act_arr, ret_arr, ep_id_arr, collect_stats = collect_teacher_dataset(
        teacher_ckpt=Path(args.teacher_ckpt),
        max_episodes=args.bc_episodes,
        max_samples=args.bc_max_samples,
        frame_stride=args.bc_frame_stride,
        gamma=args.gamma,
        step_penalty=args.step_penalty,
        starvation_mult=args.starvation_mult,
        starvation_min=args.starvation_min,
        seed_start=500_000 + args.seed * 100_000,
    )
    print(
        f"Collected {collect_stats['kept_samples']:,} clean vision frames "
        f"(stride={collect_stats['frame_stride']}, {collect_stats['dropped_samples']:,} terminal frames stripped) "
        f"from {collect_stats['episodes_played']} teacher games "
        f"(Teacher Mean: {collect_stats['teacher_mean_score']}) in {collect_stats['collect_sec']}s.\n"
    )

    bc_stats = pretrain_bc(
        model=model,
        obs_arr=obs_arr,
        mask_arr=mask_arr,
        act_arr=act_arr,
        ret_arr=ret_arr,
        ep_id_arr=ep_id_arr,
        device=device,
        epochs=args.bc_epochs,
        batch_size=args.bc_batch_size,
        lr=args.bc_lr,
        weight_decay=args.bc_weight_decay,
        label_smoothing=args.bc_label_smoothing,
        mirror_aug=args.bc_mirror_aug,
        seed=args.seed,
    )

    del obs_arr, mask_arr, act_arr, ret_arr, ep_id_arr

    stage1_val = evaluate_ppo_batched(
        model,
        seeds=VAL_SEEDS,
        device=device,
        grid_size=args.grid_size,
        starvation_mult=args.starvation_mult,
        starvation_min=args.starvation_min,
    )
    stage1_ckpt_path = run_dir / "stage1_bc_model.pth"
    best_ckpt_path = run_dir / "best_model.pth"
    last_ckpt_path = run_dir / "last_model.pth"

    save_ppo_checkpoint(
        stage1_ckpt_path,
        model,
        extra={
            "stage": "stage1_bc",
            "total_steps": 0,
            "val_mean": float(stage1_val["mean_score"]),
            "val_max": int(stage1_val["max_score"]),
            "grid_size": args.grid_size,
        },
    )
    save_ppo_checkpoint(
        ckpt_dir / "stage1_liftoff.pth",
        model,
        extra={"stage": "stage1_bc", "total_steps": 0, "grid_size": args.grid_size},
    )

    best_val_mean = float(stage1_val["mean_score"])
    best_step = 0
    save_ppo_checkpoint(
        best_ckpt_path,
        model,
        extra={
            "stage": "stage1_bc",
            "total_steps": 0,
            "val_mean": best_val_mean,
            "val_max": int(stage1_val["max_score"]),
            "grid_size": args.grid_size,
        },
    )

    print(
        f"\n[STAGE 1 LIFTOFF COMPLETE — Pure Vision Only, 0 PPO steps]\n"
        f"  Val (0..99): Mean {stage1_val['mean_score']:.2f} ± {stage1_val['std_score']:.2f} | "
        f"Med {stage1_val['median_score']:.1f} | "
        f"Min/Max: {stage1_val['min_score']}/{stage1_val['max_score']} | "
        f"Win%: {stage1_val['win_rate_pct']:.1f}% | Reasons: {stage1_val['reasons']}\n"
    )

    # =========================================================================
    # STAGE 2: BOOSTER SEPARATION (Pure Vision PPO Fine-Tuning on M5 GPU)
    # =========================================================================
    print("========== STAGE 2: BOOSTER DETACHED (Pure-Vision PPO Fine-Tuning) ==========")
    vec_env = VecSnakeEnv(
        num_envs=args.num_envs,
        grid_size=args.grid_size,
        starvation_multiplier=args.starvation_mult,
        starvation_min=args.starvation_min,
        step_penalty=args.step_penalty,
        base_seed=200_000 + args.seed * 1_000_000,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.ppo_lr, eps=1e-5)

    batch_size = args.num_envs * args.rollout_steps
    num_updates = max(1, args.total_steps // batch_size)
    milestone_updates = {
        max(1, int(num_updates * frac)) for frac in (0.25, 0.50, 0.75, 1.0)
    }

    print(
        f"Parallel Envs: {args.num_envs} | Rollout: {args.rollout_steps} ({batch_size} steps/upd) | "
        f"Updates: {num_updates} ({num_updates * batch_size:,} steps) | "
        f"Critic Warmup: {args.critic_warmup_updates} upds | "
        f"PPO LR: {args.ppo_lr}->{args.ppo_lr_min} | Clip: {args.clip_coef} | Ent: {args.ent_coef}\n"
    )

    obs_buf = np.zeros(
        (args.rollout_steps, args.num_envs, 4, args.grid_size, args.grid_size),
        dtype=np.float32,
    )
    mask_buf = np.zeros((args.rollout_steps, args.num_envs, 3), dtype=np.bool_)
    act_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.int64)
    logp_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    rew_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    done_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    val_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)

    obs, mask = vec_env.reset_all()
    recent_scores: deque[int] = deque(maxlen=100)
    total_episodes = 0
    total_steps = 0

    update_rows: List[Dict[str, float]] = []
    val_rows: List[Dict[str, float]] = [
        {"total_steps": 0.0, "val_mean": best_val_mean}
    ]

    time_rollout = 0.0
    time_ppo_gpu = 0.0
    time_eval = 0.0
    t_stage2 = time.perf_counter()

    with open(run_dir / "train_log.csv", "w", newline="") as tf, open(
        run_dir / "val_log.csv", "w", newline=""
    ) as vf:
        t_writer = csv.writer(tf)
        v_writer = csv.writer(vf)
        t_writer.writerow(
            [
                "update",
                "total_steps",
                "episodes",
                "train_ma100",
                "lr",
                "policy_loss",
                "value_loss",
                "entropy",
                "total_loss",
                "elapsed_sec",
            ]
        )
        v_writer.writerow(
            [
                "update",
                "total_steps",
                "val_mean",
                "val_std",
                "val_median",
                "val_min",
                "val_max",
                "win_rate_pct",
                "collision_cnt",
                "starvation_cnt",
            ]
        )
        s1_reasons = stage1_val["reasons"]
        v_writer.writerow(
            [
                0,
                0,
                round(best_val_mean, 3),
                round(float(stage1_val["std_score"]), 3),
                round(float(stage1_val["median_score"]), 2),
                int(stage1_val["min_score"]),
                int(stage1_val["max_score"]),
                round(float(stage1_val["win_rate_pct"]), 2),
                int(s1_reasons.get("collision", 0)),
                int(s1_reasons.get("starvation", 0)),
            ]
        )

        for update in range(1, num_updates + 1):
            in_critic_warmup = update <= args.critic_warmup_updates
            _set_critic_only_grad(model, critic_only=in_critic_warmup)

            frac = 1.0 - (update - 1) / float(num_updates)
            lr_now = max(args.ppo_lr_min, args.ppo_lr * frac)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # 1. Parallel rollout
            tr0 = time.perf_counter()
            model.eval()
            for step in range(args.rollout_steps):
                obs_buf[step] = obs
                mask_buf[step] = mask

                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
                    action_t, logp_t, _, val_t = model.get_action_and_value(
                        obs_t, action_mask=mask_t
                    )

                actions_np = action_t.cpu().numpy()
                act_buf[step] = actions_np
                logp_buf[step] = logp_t.cpu().numpy()
                val_buf[step] = val_t.cpu().numpy()

                obs, mask, rewards, dones, finished = vec_env.step(actions_np)
                rew_buf[step] = rewards
                done_buf[step] = dones
                total_steps += args.num_envs

                for info in finished:
                    total_episodes += 1
                    recent_scores.append(int(info["score"]))

            with torch.no_grad():
                last_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                _, next_val_t = model(last_obs_t)
                next_value = next_val_t.cpu().numpy()

            advantages = np.zeros_like(rew_buf)
            last_gae = np.zeros(args.num_envs, dtype=np.float32)
            for t in reversed(range(args.rollout_steps)):
                next_non_terminal = 1.0 - done_buf[t]
                next_v = next_value if t == args.rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + args.gamma * next_v * next_non_terminal - val_buf[t]
                last_gae = delta + args.gamma * args.gae_lambda * next_non_terminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf
            time_rollout += time.perf_counter() - tr0

            # 2. PPO updates on GPU
            tp0 = time.perf_counter()
            model.train()
            b_obs = torch.as_tensor(
                obs_buf.reshape(batch_size, 4, args.grid_size, args.grid_size),
                dtype=torch.float32,
                device=device,
            )
            b_mask = torch.as_tensor(
                mask_buf.reshape(batch_size, 3), dtype=torch.bool, device=device
            )
            b_act = torch.as_tensor(
                act_buf.reshape(batch_size), dtype=torch.int64, device=device
            )
            b_logp = torch.as_tensor(
                logp_buf.reshape(batch_size), dtype=torch.float32, device=device
            )
            b_adv = torch.as_tensor(
                advantages.reshape(batch_size), dtype=torch.float32, device=device
            )
            b_ret = torch.as_tensor(
                returns.reshape(batch_size), dtype=torch.float32, device=device
            )

            pg_losses, v_losses, ent_list, tot_losses = [], [], [], []
            indices = np.arange(batch_size)

            for _ in range(args.ppo_epochs):
                np.random.shuffle(indices)
                for start in range(0, batch_size, args.minibatch_size):
                    mb_idx = indices[start : start + args.minibatch_size]
                    _, new_logp, entropy, new_val = model.get_action_and_value(
                        b_obs[mb_idx], action_mask=b_mask[mb_idx], action=b_act[mb_idx]
                    )

                    v_loss = 0.5 * ((new_val - b_ret[mb_idx]) ** 2).mean()
                    ent_loss = entropy.mean()

                    if in_critic_warmup:
                        pg_loss = torch.tensor(0.0, device=device)
                        loss = args.vf_coef * v_loss
                    else:
                        log_ratio = new_logp - b_logp[mb_idx]
                        ratio = log_ratio.exp()

                        mb_adv = b_adv[mb_idx]
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(
                            ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef
                        )
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                        loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    ent_list.append(float(ent_loss.item()))
                    tot_losses.append(float(loss.item()))

            time_ppo_gpu += time.perf_counter() - tp0

            train_ma100 = float(statistics.mean(recent_scores)) if recent_scores else 0.0
            elapsed_s2 = time.perf_counter() - t_stage2
            avg_pg = statistics.mean(pg_losses)
            avg_vl = statistics.mean(v_losses)
            avg_ent = statistics.mean(ent_list)
            avg_tot = statistics.mean(tot_losses)

            t_writer.writerow(
                [
                    update,
                    total_steps,
                    total_episodes,
                    round(train_ma100, 3),
                    round(lr_now, 6),
                    round(avg_pg, 5),
                    round(avg_vl, 5),
                    round(avg_ent, 5),
                    round(avg_tot, 5),
                    round(elapsed_s2, 2),
                ]
            )
            update_rows.append(
                {
                    "total_steps": float(total_steps),
                    "train_ma100": train_ma100,
                    "entropy": avg_ent,
                    "total_loss": avg_tot,
                }
            )

            if update in milestone_updates:
                save_ppo_checkpoint(
                    ckpt_dir / f"step_{total_steps:07d}.pth",
                    model,
                    extra={
                        "update": update,
                        "total_steps": total_steps,
                        "grid_size": args.grid_size,
                    },
                )

            if update % args.log_every == 0 or update == 1:
                sps = total_steps / elapsed_s2 if elapsed_s2 > 0 else 0.0
                tag = " [critic-cal]" if in_critic_warmup else ""
                print(
                    f"Upd {update:>4d}/{num_updates} | Steps: {total_steps/1e6:>5.2f}M | "
                    f"Eps: {total_episodes:>5d} | MA100: {train_ma100:>5.2f} | "
                    f"Ent: {avg_ent:.3f} | Loss: {avg_tot:+.4f} | "
                    f"Steps/s: {sps:>6.0f} | Time: {elapsed_s2:>5.1f}s{tag}"
                )

            if update % args.eval_every == 0 or update == num_updates:
                te0 = time.perf_counter()
                val_stats = evaluate_ppo_batched(
                    model,
                    seeds=VAL_SEEDS,
                    device=device,
                    grid_size=args.grid_size,
                    starvation_mult=args.starvation_mult,
                    starvation_min=args.starvation_min,
                )
                time_eval += time.perf_counter() - te0

                v_mean = float(val_stats["mean_score"])
                v_reasons = val_stats["reasons"]
                v_writer.writerow(
                    [
                        update,
                        total_steps,
                        round(v_mean, 3),
                        round(float(val_stats["std_score"]), 3),
                        round(float(val_stats["median_score"]), 2),
                        int(val_stats["min_score"]),
                        int(val_stats["max_score"]),
                        round(float(val_stats["win_rate_pct"]), 2),
                        int(v_reasons.get("collision", 0)),
                        int(v_reasons.get("starvation", 0)),
                    ]
                )
                vf.flush()
                tf.flush()

                val_rows.append({"total_steps": float(total_steps), "val_mean": v_mean})

                marker = ""
                if v_mean > best_val_mean:
                    best_val_mean = v_mean
                    best_step = total_steps
                    save_ppo_checkpoint(
                        best_ckpt_path,
                        model,
                        optimizer=optimizer,
                        extra={
                            "stage": "stage2_ppo",
                            "update": update,
                            "total_steps": total_steps,
                            "val_mean": v_mean,
                            "val_max": int(val_stats["max_score"]),
                            "grid_size": args.grid_size,
                        },
                    )
                    marker = "  <-- NEW BEST"

                print(
                    f"  [VAL @ {total_steps/1e6:>4.2f}M] Mean: {v_mean:>5.2f} ± {val_stats['std_score']:>4.2f} | "
                    f"Med: {val_stats['median_score']:>5.1f} | "
                    f"Min/Max: {val_stats['min_score']:>2d}/{val_stats['max_score']:>3d} | "
                    f"Win%: {val_stats['win_rate_pct']:>4.1f}% | Reasons: {v_reasons}{marker}"
                )

    _set_critic_only_grad(model, critic_only=False)
    save_ppo_checkpoint(
        last_ckpt_path,
        model,
        optimizer=optimizer,
        extra={
            "stage": "stage2_ppo",
            "update": num_updates,
            "total_steps": total_steps,
            "grid_size": args.grid_size,
        },
    )

    plot_path = save_v2_plots(run_dir, update_rows, val_rows, args.name)

    best_model, _ = load_ppo_checkpoint(best_ckpt_path, device=device)
    best_diag = evaluate_ppo_batched(
        best_model,
        seeds=VAL_SEEDS,
        device=device,
        grid_size=args.grid_size,
        starvation_mult=args.starvation_mult,
        starvation_min=args.starvation_min,
    )

    total_time = time.perf_counter() - t_overall
    stage2_time = time.perf_counter() - t_stage2
    summary = {
        "run_name": args.name,
        "device": str(device),
        "params": param_count,
        "stage1_collection": collect_stats,
        "stage1_bc": bc_stats,
        "stage1_val": stage1_val,
        "stage2_steps": total_steps,
        "stage2_episodes": total_episodes,
        "stage2_steps_per_sec": round(total_steps / max(1e-6, stage2_time), 1),
        "profiling": {
            "stage1_total_sec": round(collect_stats["collect_sec"] + bc_stats["bc_train_sec"], 2),
            "stage2_rollout_sec": round(time_rollout, 2),
            "stage2_ppo_gpu_sec": round(time_ppo_gpu, 2),
            "stage2_eval_sec": round(time_eval, 2),
            "overall_sec": round(total_time, 2),
        },
        "best_step": best_step,
        "best_validation": best_diag,
    }
    summary_path = run_dir / "summary.json"
    with open(summary_path, "w") as sf:
        json.dump(summary, sf, indent=2)

    print("\n================ MODEL 4 BOOSTER RUN COMPLETE ================")
    print(f"Run folder       : {run_dir}/")
    print(f"Device           : {device} | Params: {param_count:,}")
    print(
        f"Stage 1 Liftoff  : Mean {stage1_val['mean_score']:.2f} | "
        f"Med {stage1_val['median_score']:.1f} | Max {stage1_val['max_score']} | "
        f"Win%: {stage1_val['win_rate_pct']:.1f}%"
    )
    print(
        f"Best Overall Val : Mean {best_diag['mean_score']:.2f} ± {best_diag['std_score']:.2f} | "
        f"Med {best_diag['median_score']:.1f} | Max {best_diag['max_score']} | "
        f"Win%: {best_diag['win_rate_pct']:.1f}% (at Stage 2 step {best_step:,})"
    )
    print(
        f"Timing           : Stage 1 = {summary['profiling']['stage1_total_sec']}s | "
        f"Stage 2 Rollout = {time_rollout:.1f}s | PPO GPU = {time_ppo_gpu:.1f}s | "
        f"Eval = {time_eval:.1f}s | Total = {total_time:.1f}s"
    )
    print(f"Saved plot       : {plot_path}")
    print(f"Saved summary    : {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Model 4 Booster: Diverse Calibrated BC -> Sharp Pure-Vision PPO."
    )
    parser.add_argument("--name", type=str, default="cnn_ppo_v2_2")
    parser.add_argument(
        "--teacher-ckpt", type=str, default="runs/dueling_maze_v1/best_model.pth"
    )
    parser.add_argument("--grid-size", type=int, default=12)
    # Architecture
    parser.add_argument("--conv-channels", type=int, default=32)
    parser.add_argument("--bottleneck-channels", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=256)
    # Stage 1: Rocket Booster (BC Distillation)
    parser.add_argument("--bc-episodes", type=int, default=350)
    parser.add_argument("--bc-max-samples", type=int, default=160_000)
    parser.add_argument("--bc-frame-stride", type=int, default=4)
    parser.add_argument("--bc-epochs", type=int, default=10)
    parser.add_argument("--bc-batch-size", type=int, default=512)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--bc-weight-decay", type=float, default=1e-4)
    parser.add_argument("--bc-label-smoothing", type=float, default=0.08)
    parser.add_argument("--bc-mirror-aug", action="store_true")
    # Stage 2: Pure Vision PPO Fine-Tuning
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--total-steps", type=int, default=3_000_000)
    parser.add_argument("--critic-warmup-updates", type=int, default=5)
    parser.add_argument("--ppo-lr", type=float, default=2.5e-4)
    parser.add_argument("--ppo-lr-min", type=float, default=3e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--step-penalty", type=float, default=-0.002)
    parser.add_argument("--starvation-mult", type=int, default=6)
    parser.add_argument("--starvation-min", type=int, default=160)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=15)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train_v2(args)


if __name__ == "__main__":
    main()

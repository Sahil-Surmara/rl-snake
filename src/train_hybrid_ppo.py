from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
import json
from pathlib import Path
import statistics
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from hybrid_ppo import (
    HybridVisionMazePolicy,
    VecHybridSnakeEnv,
    load_hybrid_checkpoint,
    save_hybrid_checkpoint,
)
from ppo_cnn import get_action_mask, get_egocentric_grid_obs, select_device
from snake_env import SnakeEnv

VAL_SEEDS = list(range(100))  # Locked validation split: 0..99


@torch.no_grad()
def evaluate_hybrid_batched(
    model: HybridVisionMazePolicy,
    seeds: List[int],
    device: torch.device,
    grid_size: int = 12,
    starvation_mult: int = 6,
    starvation_min: int = 160,
) -> Dict[str, object]:
    """Runs all validation games simultaneously in batched GPU forward passes."""
    model.eval()
    envs = [
        SnakeEnv(
            grid_size=grid_size,
            starvation_multiplier=starvation_mult,
            starvation_min=starvation_min,
            feature_mode="maze",
        )
        for _ in seeds
    ]
    vec_states = [env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)]

    active_indices = list(range(len(envs)))
    scores = [0] * len(envs)
    reasons: Counter[str] = Counter()

    while active_indices:
        grid_arr = np.stack(
            [get_egocentric_grid_obs(envs[i]) for i in active_indices], axis=0
        )
        vec_arr = np.stack([vec_states[i] for i in active_indices], axis=0)
        mask_arr = np.stack(
            [get_action_mask(envs[i]) for i in active_indices], axis=0
        )

        grid_t = torch.as_tensor(grid_arr, dtype=torch.float32, device=device)
        vec_t = torch.as_tensor(vec_arr, dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(mask_arr, dtype=torch.bool, device=device)
        logits, _ = model(grid_t, vec_t, action_mask=mask_t)
        actions = logits.argmax(dim=-1).cpu().numpy()

        still_active = []
        for idx, act in zip(active_indices, actions):
            next_vec, _, terminated, truncated, info = envs[idx].step(int(act))
            vec_states[idx] = next_vec
            if terminated or truncated:
                scores[idx] = int(info["score"])
                reasons[str(info["reason"])] += 1
            else:
                still_active.append(idx)
        active_indices = still_active

    model.train()
    return {
        "episodes": len(seeds),
        "mean_score": float(statistics.mean(scores)),
        "std_score": float(statistics.stdev(scores)) if len(scores) > 1 else 0.0,
        "median_score": float(statistics.median(scores)),
        "min_score": int(min(scores)),
        "max_score": int(max(scores)),
        "win_rate_pct": float(100.0 * reasons["win"] / len(seeds)),
        "reasons": {k: int(v) for k, v in reasons.items()},
    }


def save_hybrid_plots(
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
        f"Model 5: Hybrid Dual-Branch Vision + Maze PPO — {run_name}",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0]
    ax.plot(steps, ma_scores, color="#1F4E79", linewidth=2.0, label="Train 100-ep MA")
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
            label="Val mean (seeds 0..99, greedy)",
        )
    ax.axhline(35.69, color="#F58518", linestyle="--", linewidth=1.2, label="BFS baseline (35.7)")
    ax.axhline(78.41, color="#7B1FA2", linestyle="-.", linewidth=1.3, label="Model 4 v2.2 Pure CNN (78.4)")
    ax.axhline(100.80, color="#2E7D32", linestyle=":", linewidth=1.6, label="Model 3 Dueling Maze DQN (100.8)")
    ax.set_ylabel("Score (Apples)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1]
    ax.plot(steps, losses, color="#72B7B2", linewidth=1.4)
    ax.set_ylabel("PPO Total Loss")
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(steps, entropies, color="#54A24B", linewidth=1.8)
    ax.set_ylabel("Policy Entropy")
    ax.set_xlabel("Total Environment Steps (Millions)")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path = run_dir / "training_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def train_hybrid(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_dir = Path("runs") / args.name
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    vec_env = VecHybridSnakeEnv(
        num_envs=args.num_envs,
        grid_size=args.grid_size,
        starvation_multiplier=args.starvation_mult,
        starvation_min=args.starvation_min,
        step_penalty=args.step_penalty,
        base_seed=300_000 + args.seed * 1_000_000,
    )

    model = HybridVisionMazePolicy(
        grid_size=args.grid_size,
        in_channels=4,
        vec_dim=25,
        action_dim=3,
        conv_channels=args.conv_channels,
        bottleneck_channels=args.bottleneck_channels,
        vision_embed_dim=args.vision_embed_dim,
        vec_embed_dim=args.vec_embed_dim,
        fusion_dim=args.fusion_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    batch_size = args.num_envs * args.rollout_steps
    num_updates = max(1, args.total_steps // batch_size)
    param_count = sum(p.numel() for p in model.parameters())

    milestone_updates = {
        max(1, int(num_updates * frac)) for frac in (0.10, 0.25, 0.50, 0.75, 1.0)
    }

    print(f"Starting Model 5 Hybrid PPO run '{args.name}' -> {run_dir}/")
    print(
        f"Device: {device} | Params: {param_count:,} | Grid: {args.grid_size}x{args.grid_size} | "
        f"Parallel Envs: {args.num_envs} | Rollout: {args.rollout_steps} ({batch_size} steps/upd) | "
        f"Updates: {num_updates} ({num_updates * batch_size:,} steps) | LR: {args.lr}->{args.lr_min}\n"
    )

    grid_buf = np.zeros(
        (args.rollout_steps, args.num_envs, 4, args.grid_size, args.grid_size),
        dtype=np.float32,
    )
    vec_buf = np.zeros((args.rollout_steps, args.num_envs, 25), dtype=np.float32)
    mask_buf = np.zeros((args.rollout_steps, args.num_envs, 3), dtype=np.bool_)
    act_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.int64)
    logp_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    rew_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    done_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    val_buf = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)

    grid_obs, vec_obs, mask = vec_env.reset_all()
    recent_scores: deque[int] = deque(maxlen=100)
    total_episodes = 0
    total_steps = 0

    best_val_mean = -1.0
    best_step = 0
    best_ckpt_path = run_dir / "best_model.pth"
    last_ckpt_path = run_dir / "last_model.pth"

    update_rows: List[Dict[str, float]] = []
    val_rows: List[Dict[str, float]] = []

    time_rollout = 0.0
    time_ppo_gpu = 0.0
    time_eval = 0.0
    t_start = time.perf_counter()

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

        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1) / float(num_updates)
            lr_now = max(args.lr_min, args.lr * frac)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # 1. Parallel rollout (32 envs, Vision + Maze sensors)
            tr0 = time.perf_counter()
            model.eval()
            for step in range(args.rollout_steps):
                grid_buf[step] = grid_obs
                vec_buf[step] = vec_obs
                mask_buf[step] = mask

                with torch.no_grad():
                    grid_t = torch.as_tensor(grid_obs, dtype=torch.float32, device=device)
                    vec_t = torch.as_tensor(vec_obs, dtype=torch.float32, device=device)
                    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
                    action_t, logp_t, _, val_t = model.get_action_and_value(
                        grid_t, vec_t, action_mask=mask_t
                    )

                actions_np = action_t.cpu().numpy()
                act_buf[step] = actions_np
                logp_buf[step] = logp_t.cpu().numpy()
                val_buf[step] = val_t.cpu().numpy()

                grid_obs, vec_obs, mask, rewards, dones, finished = vec_env.step(actions_np)
                rew_buf[step] = rewards
                done_buf[step] = dones
                total_steps += args.num_envs

                for info in finished:
                    total_episodes += 1
                    recent_scores.append(int(info["score"]))

            with torch.no_grad():
                last_grid_t = torch.as_tensor(grid_obs, dtype=torch.float32, device=device)
                last_vec_t = torch.as_tensor(vec_obs, dtype=torch.float32, device=device)
                _, next_val_t = model(last_grid_t, last_vec_t)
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

            # 2. PPO clipped updates on M5 GPU
            tp0 = time.perf_counter()
            model.train()
            b_grid = torch.as_tensor(
                grid_buf.reshape(batch_size, 4, args.grid_size, args.grid_size),
                dtype=torch.float32,
                device=device,
            )
            b_vec = torch.as_tensor(
                vec_buf.reshape(batch_size, 25), dtype=torch.float32, device=device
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
                        b_grid[mb_idx],
                        b_vec[mb_idx],
                        action_mask=b_mask[mb_idx],
                        action=b_act[mb_idx],
                    )

                    log_ratio = new_logp - b_logp[mb_idx]
                    ratio = log_ratio.exp()

                    mb_adv = b_adv[mb_idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(
                        ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef
                    )
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss = 0.5 * ((new_val - b_ret[mb_idx]) ** 2).mean()
                    ent_loss = entropy.mean()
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
            elapsed = time.perf_counter() - t_start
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
                    round(elapsed, 2),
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
                save_hybrid_checkpoint(
                    ckpt_dir / f"step_{total_steps:07d}.pth",
                    model,
                    extra={
                        "update": int(update),
                        "total_steps": int(total_steps),
                        "grid_size": int(args.grid_size),
                    },
                )

            if update % args.log_every == 0 or update == 1:
                sps = total_steps / elapsed if elapsed > 0 else 0.0
                print(
                    f"Upd {update:>4d}/{num_updates} | Steps: {total_steps/1e6:>5.2f}M | "
                    f"Eps: {total_episodes:>5d} | MA100: {train_ma100:>5.2f} | "
                    f"Ent: {avg_ent:.3f} | Loss: {avg_tot:+.4f} | "
                    f"Steps/s: {sps:>6.0f} | Time: {elapsed:>5.1f}s"
                )

            if update % args.eval_every == 0 or update == num_updates:
                te0 = time.perf_counter()
                val_stats = evaluate_hybrid_batched(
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
                    save_hybrid_checkpoint(
                        best_ckpt_path,
                        model,
                        optimizer=optimizer,
                        extra={
                            "update": int(update),
                            "total_steps": int(total_steps),
                            "val_mean": float(v_mean),
                            "val_max": int(val_stats["max_score"]),
                            "grid_size": int(args.grid_size),
                        },
                    )
                    marker = "  <-- NEW BEST"

                print(
                    f"  [VAL @ {total_steps/1e6:>4.2f}M] Mean: {v_mean:>5.2f} ± {val_stats['std_score']:>4.2f} | "
                    f"Med: {val_stats['median_score']:>5.1f} | "
                    f"Min/Max: {val_stats['min_score']:>2d}/{val_stats['max_score']:>3d} | "
                    f"Win%: {val_stats['win_rate_pct']:>4.1f}% | Reasons: {v_reasons}{marker}"
                )

    save_hybrid_checkpoint(
        last_ckpt_path,
        model,
        optimizer=optimizer,
        extra={
            "update": int(num_updates),
            "total_steps": int(total_steps),
            "grid_size": int(args.grid_size),
        },
    )

    plot_path = save_hybrid_plots(run_dir, update_rows, val_rows, args.name)

    best_model, _ = load_hybrid_checkpoint(best_ckpt_path, device=device)
    best_diag = evaluate_hybrid_batched(
        best_model,
        seeds=VAL_SEEDS,
        device=device,
        grid_size=args.grid_size,
        starvation_mult=args.starvation_mult,
        starvation_min=args.starvation_min,
    )

    total_time = time.perf_counter() - t_start
    profiling = {
        "rollout_sec": round(time_rollout, 2),
        "ppo_gpu_sec": round(time_ppo_gpu, 2),
        "eval_sec": round(time_eval, 2),
        "total_sec": round(total_time, 2),
    }

    summary = {
        "run_name": args.name,
        "device": str(device),
        "params": param_count,
        "hyperparameters": vars(args),
        "total_steps": total_steps,
        "total_episodes": total_episodes,
        "avg_steps_per_sec": round(total_steps / total_time, 1),
        "profiling": profiling,
        "best_step": best_step,
        "best_validation": best_diag,
    }
    summary_path = run_dir / "summary.json"
    with open(summary_path, "w") as sf:
        json.dump(summary, sf, indent=2)

    print("\n================ MODEL 5 HYBRID PPO COMPLETE ================")
    print(f"Run folder     : {run_dir}/")
    print(f"Device         : {device} | Params: {param_count:,}")
    print(f"Best step      : {best_step:,}")
    print(
        f"Best Val (0..99): Mean {best_diag['mean_score']:.2f} ± {best_diag['std_score']:.2f} | "
        f"Med {best_diag['median_score']:.1f} | Max {best_diag['max_score']} | "
        f"Win%: {best_diag['win_rate_pct']:.1f}% | Reasons: {best_diag['reasons']}"
    )
    print(
        f"Profiling      : Rollout (32 envs + BFS) = {profiling['rollout_sec']}s | "
        f"PPO GPU = {profiling['ppo_gpu_sec']}s | Batched Eval = {profiling['eval_sec']}s"
    )
    print(f"Elapsed time   : {total_time:.1f}s ({total_steps / total_time:.0f} steps/s)")
    print(f"Saved plot     : {plot_path}")
    print(f"Saved summary  : {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Model 5: Hybrid Dual-Branch Vision CNN + Maze-Spatial PPO."
    )
    parser.add_argument("--name", type=str, default="hybrid_ppo_v1")
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    # Architecture
    parser.add_argument("--conv-channels", type=int, default=32)
    parser.add_argument("--bottleneck-channels", type=int, default=12)
    parser.add_argument("--vision-embed-dim", type=int, default=192)
    parser.add_argument("--vec-embed-dim", type=int, default=128)
    parser.add_argument("--fusion-dim", type=int, default=256)
    # PPO hyperparameters
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min", type=float, default=4e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.012)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--step-penalty", type=float, default=-0.002)
    parser.add_argument("--starvation-mult", type=int, default=6)
    parser.add_argument("--starvation-min", type=int, default=160)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=15)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train_hybrid(args)


if __name__ == "__main__":
    main()

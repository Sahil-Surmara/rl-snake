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

from dqn_agent import DoubleDQNAgent
from snake_env import VALID_FEATURE_MODES, SnakeEnv

VAL_SEEDS = list(range(100))  # Locked validation split: 0..99


def evaluate_agent(
    agent: DoubleDQNAgent,
    seeds: List[int],
    grid_size: int = 12,
    feature_mode: str = "basic",
    starvation_mult: int = 4,
    starvation_min: int = 0,
    check_neurons: bool = False,
) -> Dict[str, object]:
    """Deterministic (epsilon=0) evaluation on a fixed list of seeds."""
    env = SnakeEnv(
        grid_size=grid_size,
        feature_mode=feature_mode,
        starvation_multiplier=starvation_mult,
        starvation_min=starvation_min,
    )
    scores: List[int] = []
    reasons: Counter[str] = Counter()
    probe_states: List[np.ndarray] = []

    for seed in seeds:
        state, _ = env.reset(seed=seed)
        while not env.done:
            if check_neurons and len(probe_states) < 2000:
                probe_states.append(state)
            action = agent.select_action(state, epsilon=0.0)
            state, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                scores.append(int(info["score"]))
                reasons[str(info["reason"])] += 1

    result: Dict[str, object] = {
        "episodes": len(seeds),
        "mean_score": float(statistics.mean(scores)),
        "std_score": float(statistics.stdev(scores)) if len(scores) > 1 else 0.0,
        "median_score": float(statistics.median(scores)),
        "min_score": int(min(scores)),
        "max_score": int(max(scores)),
        "win_rate_pct": float(100.0 * reasons["win"] / len(seeds)),
        "reasons": {k: int(v) for k, v in reasons.items()},
    }

    if check_neurons and probe_states:
        with torch.no_grad():
            x = torch.as_tensor(
                np.asarray(probe_states, dtype=np.float32), device=agent.device
            )
            h1 = torch.nn.functional.leaky_relu(agent.online_net.fc1(x), 0.01)
            h2 = torch.nn.functional.leaky_relu(agent.online_net.fc2(h1), 0.01)
            dormant_h1 = float((h1.max(dim=0).values <= 0.0).float().mean().item() * 100.0)
            dormant_h2 = float((h2.max(dim=0).values <= 0.0).float().mean().item() * 100.0)
            result["dormant_h1_pct"] = round(dormant_h1, 2)
            result["dormant_h2_pct"] = round(dormant_h2, 2)

    return result


def save_training_plots(
    run_dir: Path,
    train_rows: List[Dict[str, float]],
    val_rows: List[Dict[str, float]],
    run_name: str,
) -> Path:
    episodes = [r["episode"] for r in train_rows]
    scores = [r["score"] for r in train_rows]
    losses = [r["avg_loss"] for r in train_rows]
    epsilons = [r["epsilon"] for r in train_rows]

    ma_scores = []
    window: deque[float] = deque(maxlen=100)
    for sc in scores:
        window.append(sc)
        ma_scores.append(sum(window) / len(window))

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    fig.suptitle(f"Double DQN Snake Training — {run_name}", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.plot(episodes, scores, alpha=0.22, color="#4C78A8", label="Train score (per ep)")
    ax.plot(episodes, ma_scores, color="#1F4E79", linewidth=2.0, label="Train 100-ep MA")
    if val_rows:
        v_eps = [r["episode"] for r in val_rows]
        v_means = [r["val_mean"] for r in val_rows]
        ax.plot(
            v_eps,
            v_means,
            color="#E45756",
            marker="o",
            linewidth=2.0,
            markersize=4,
            label="Val mean (seeds 0..99, eps=0)",
        )
    ax.axhline(21.12, color="#888888", linestyle=":", linewidth=1.2, label="Greedy-Safe baseline (21.1)")
    ax.axhline(35.69, color="#F58518", linestyle="--", linewidth=1.4, label="BFS baseline (35.7)")
    ax.set_ylabel("Score (Apples)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5)

    ax = axes[1]
    valid_loss_eps = [e for e, l in zip(episodes, losses) if l >= 0]
    valid_losses = [l for l in losses if l >= 0]
    if valid_losses:
        ax.plot(valid_loss_eps, valid_losses, color="#72B7B2", alpha=0.8, linewidth=1.2)
    ax.set_ylabel("Avg Huber TD Loss")
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(episodes, epsilons, color="#54A24B", linewidth=1.8)
    ax.set_ylabel("Epsilon")
    ax.set_xlabel("Episode")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path = run_dir / "training_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def train(args: argparse.Namespace) -> None:
    run_dir = Path("runs") / args.name
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = SnakeEnv(
        grid_size=args.grid_size,
        feature_mode=args.feature_mode,
        starvation_multiplier=args.starvation_mult,
        starvation_min=args.starvation_min,
        step_penalty=args.step_penalty,
    )
    init_state, _ = env.reset(seed=args.seed)
    state_dim = int(init_state.shape[0])

    agent = DoubleDQNAgent(
        state_dim=state_dim,
        action_dim=3,
        hidden_dim=args.hidden_dim,
        arch=args.arch,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        min_buffer_size=args.min_buffer_size,
        target_update_freq=args.target_update_freq,
        grad_clip_norm=args.grad_clip,
        device=args.device,
        seed=args.seed,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.optimizer, T_max=args.episodes, eta_min=args.lr_min
    )

    eps_decay_episodes = (
        args.eps_decay_episodes
        if args.eps_decay_episodes > 0
        else max(1, int(args.episodes * 0.4))
    )

    milestone_eps = {250, 500, 1000, 2000, 3000, args.episodes}

    train_log_path = run_dir / "train_log.csv"
    val_log_path = run_dir / "val_log.csv"
    best_ckpt_path = run_dir / "best_model.pth"
    last_ckpt_path = run_dir / "last_model.pth"

    train_rows: List[Dict[str, float]] = []
    val_rows: List[Dict[str, float]] = []

    best_val_mean = -1.0
    best_episode = 0

    total_env_steps = 0
    recent_scores: deque[int] = deque(maxlen=100)

    time_env_step = 0.0
    time_action_select = 0.0
    time_dqn_update = 0.0
    time_eval = 0.0

    t_start = time.perf_counter()

    print(f"Starting run '{args.name}' -> saving artifacts to {run_dir}/")
    print(
        f"Arch: {args.arch} | Mode: {args.feature_mode} (state_dim={state_dim}) | "
        f"Episodes: {args.episodes} | Hidden: {args.hidden_dim} | "
        f"LR: {args.lr}->{args.lr_min} | StepPen: {args.step_penalty} | "
        f"Starv: {args.starvation_mult}x (min {args.starvation_min})\n"
    )

    with open(train_log_path, "w", newline="") as tf, open(
        val_log_path, "w", newline=""
    ) as vf:
        train_writer = csv.writer(tf)
        val_writer = csv.writer(vf)

        train_writer.writerow(
            [
                "episode",
                "score",
                "length",
                "ep_steps",
                "total_env_steps",
                "ep_reward",
                "epsilon",
                "lr",
                "avg_loss",
                "reason",
                "elapsed_sec",
            ]
        )
        val_writer.writerow(
            [
                "episode",
                "total_env_steps",
                "val_mean",
                "val_std",
                "val_median",
                "val_min",
                "val_max",
                "win_rate_pct",
                "collision_cnt",
                "starvation_cnt",
                "truncation_cnt",
            ]
        )

        for ep in range(1, args.episodes + 1):
            frac = min(1.0, (ep - 1) / float(eps_decay_episodes))
            epsilon = args.eps_start + frac * (args.eps_end - args.eps_start)
            current_lr = agent.optimizer.param_groups[0]["lr"]

            train_seed = 10_000 + args.seed * 1_000_000 + ep
            state, _ = env.reset(seed=train_seed)

            ep_reward = 0.0
            ep_losses: List[float] = []
            reason = "alive"

            while not env.done:
                t0 = time.perf_counter()
                action = agent.select_action(state, epsilon=epsilon)
                t1 = time.perf_counter()
                next_state, reward, terminated, truncated, info = env.step(action)
                t2 = time.perf_counter()

                time_action_select += t1 - t0
                time_env_step += t2 - t1

                agent.store_transition(state, action, reward, next_state, terminated)
                state = next_state
                ep_reward += reward
                total_env_steps += 1

                if total_env_steps % args.train_freq == 0:
                    tu0 = time.perf_counter()
                    loss = agent.train_step()
                    time_dqn_update += time.perf_counter() - tu0
                    if loss is not None:
                        ep_losses.append(loss)

                if terminated or truncated:
                    reason = str(info["reason"])

            agent.optimizer.step()
            scheduler.step()

            score = int(info["score"])
            recent_scores.append(score)
            avg_loss = float(statistics.mean(ep_losses)) if ep_losses else -1.0
            elapsed = time.perf_counter() - t_start

            train_writer.writerow(
                [
                    ep,
                    score,
                    int(info["length"]),
                    int(info["total_steps"]),
                    total_env_steps,
                    round(ep_reward, 4),
                    round(epsilon, 5),
                    round(current_lr, 6),
                    round(avg_loss, 6) if avg_loss >= 0 else "",
                    reason,
                    round(elapsed, 2),
                ]
            )
            train_rows.append(
                {
                    "episode": float(ep),
                    "score": float(score),
                    "avg_loss": avg_loss,
                    "epsilon": epsilon,
                }
            )

            if ep in milestone_eps:
                agent.save(
                    ckpt_dir / f"ep_{ep:04d}.pth",
                    extra={
                        "episode": int(ep),
                        "grid_size": int(args.grid_size),
                        "feature_mode": args.feature_mode,
                        "arch": args.arch,
                    },
                )

            if ep % args.log_every == 0 or ep == 1:
                ma100 = statistics.mean(recent_scores)
                sps = total_env_steps / elapsed if elapsed > 0 else 0.0
                loss_str = f"{avg_loss:.4f}" if avg_loss >= 0 else "warmup"
                print(
                    f"Ep {ep:>5d}/{args.episodes} | "
                    f"Score: {score:>3d} | MA100: {ma100:>5.2f} | "
                    f"Eps: {epsilon:.3f} | LR: {current_lr:.5f} | Loss: {loss_str:>7} | "
                    f"Steps/s: {sps:>6.0f} | Time: {elapsed:>5.1f}s"
                )

            if ep % args.eval_every == 0 or ep == args.episodes:
                te0 = time.perf_counter()
                val_stats = evaluate_agent(
                    agent,
                    seeds=VAL_SEEDS,
                    grid_size=args.grid_size,
                    feature_mode=args.feature_mode,
                    starvation_mult=args.starvation_mult,
                    starvation_min=args.starvation_min,
                    check_neurons=(ep == args.episodes),
                )
                time_eval += time.perf_counter() - te0

                v_mean = float(val_stats["mean_score"])
                v_reasons = val_stats["reasons"]
                val_writer.writerow(
                    [
                        ep,
                        total_env_steps,
                        round(v_mean, 3),
                        round(float(val_stats["std_score"]), 3),
                        round(float(val_stats["median_score"]), 2),
                        int(val_stats["min_score"]),
                        int(val_stats["max_score"]),
                        round(float(val_stats["win_rate_pct"]), 2),
                        int(v_reasons.get("collision", 0)),
                        int(v_reasons.get("starvation", 0)),
                        int(v_reasons.get("truncation", 0)),
                    ]
                )
                vf.flush()
                tf.flush()

                val_rows.append({"episode": float(ep), "val_mean": v_mean})

                marker = ""
                if v_mean > best_val_mean:
                    best_val_mean = v_mean
                    best_episode = ep
                    agent.save(
                        best_ckpt_path,
                        extra={
                            "episode": int(ep),
                            "val_mean": float(v_mean),
                            "val_max": int(val_stats["max_score"]),
                            "grid_size": int(args.grid_size),
                            "feature_mode": args.feature_mode,
                            "arch": args.arch,
                        },
                    )
                    marker = "  <-- NEW BEST"

                print(
                    f"  [VAL @ Ep {ep:>5d}] Mean: {v_mean:>5.2f} ± {val_stats['std_score']:>4.2f} | "
                    f"Med: {val_stats['median_score']:>5.1f} | "
                    f"Min/Max: {val_stats['min_score']:>2d}/{val_stats['max_score']:>3d} | "
                    f"Win%: {val_stats['win_rate_pct']:>4.1f}% | Reasons: {v_reasons}{marker}"
                )

    agent.save(
        last_ckpt_path,
        extra={
            "episode": int(args.episodes),
            "val_mean": float(val_rows[-1]["val_mean"]) if val_rows else 0.0,
            "grid_size": int(args.grid_size),
            "feature_mode": args.feature_mode,
            "arch": args.arch,
        },
    )

    plot_path = save_training_plots(run_dir, train_rows, val_rows, args.name)

    agent.load(best_ckpt_path, load_optimizer=False)
    best_diag = evaluate_agent(
        agent,
        seeds=VAL_SEEDS,
        grid_size=args.grid_size,
        feature_mode=args.feature_mode,
        starvation_mult=args.starvation_mult,
        starvation_min=args.starvation_min,
        check_neurons=True,
    )

    total_time = time.perf_counter() - t_start
    profiling = {
        "env_step_sec": round(time_env_step, 2),
        "env_step_us_per_step": round(1e6 * time_env_step / max(1, total_env_steps), 2),
        "action_select_sec": round(time_action_select, 2),
        "dqn_update_sec": round(time_dqn_update, 2),
        "dqn_update_us_per_update": round(
            1e6 * time_dqn_update / max(1, agent.update_steps), 2
        ),
        "eval_sec": round(time_eval, 2),
        "total_sec": round(total_time, 2),
    }

    summary = {
        "run_name": args.name,
        "hyperparameters": vars(args),
        "total_env_steps": total_env_steps,
        "total_gradient_updates": agent.update_steps,
        "total_elapsed_sec": round(total_time, 2),
        "avg_env_steps_per_sec": round(total_env_steps / total_time, 1),
        "profiling": profiling,
        "best_episode": best_episode,
        "best_validation": best_diag,
    }
    summary_path = run_dir / "summary.json"
    with open(summary_path, "w") as sf:
        json.dump(summary, sf, indent=2)

    print("\n================ TRAINING COMPLETE ================")
    print(f"Run folder     : {run_dir}/")
    print(f"Arch / Mode    : {args.arch} / {args.feature_mode} ({state_dim} features)")
    print(f"Best episode   : {best_episode}")
    print(
        f"Best Val (0..99): Mean {best_diag['mean_score']:.2f} ± {best_diag['std_score']:.2f} | "
        f"Med {best_diag['median_score']:.1f} | Max {best_diag['max_score']} | "
        f"Win%: {best_diag['win_rate_pct']:.1f}%"
    )
    print(
        f"Neuron health  : Dormant H1 = {best_diag.get('dormant_h1_pct', 0.0)}% | "
        f"Dormant H2 = {best_diag.get('dormant_h2_pct', 0.0)}%"
    )
    print(f"Elapsed time   : {total_time:.1f}s ({total_env_steps / total_time:.0f} env steps/s)")
    print(f"Saved plot     : {plot_path}")
    print(f"Saved summary  : {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Double DQN on SnakeEnv.")
    parser.add_argument("--name", type=str, default="dqn_10feat_v1")
    parser.add_argument("--arch", choices=["mlp", "dueling"], default="mlp")
    parser.add_argument("--feature-mode", choices=VALID_FEATURE_MODES, default="basic")
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-capacity", type=int, default=50_000)
    parser.add_argument("--min-buffer-size", type=int, default=1_000)
    parser.add_argument("--target-update-freq", type=int, default=500)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--step-penalty", type=float, default=0.0)
    parser.add_argument("--starvation-mult", type=int, default=4)
    parser.add_argument("--starvation-min", type=int, default=0)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.01)
    parser.add_argument("--eps-decay-episodes", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()

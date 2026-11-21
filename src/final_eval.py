from __future__ import annotations

from collections import Counter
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

from baselines import (
    BFSPolicy,
    GreedySafePolicy,
    HamiltonianPolicy,
    RandomPolicy,
)
from dqn_agent import DoubleDQNAgent
from hybrid_ppo import load_hybrid_checkpoint
from ppo_cnn import (
    get_action_mask,
    get_egocentric_grid_obs,
    load_ppo_checkpoint,
    select_device,
)
from snake_env import SnakeEnv

TEST_SEEDS = list(range(1000, 1200))  # Locked held-out test split (200 unseen games)
CPP_REPO_REF_MEAN = 35.0
EVAL_STARV_MULT = 6
EVAL_STARV_MIN = 160


def _summarize(name: str, display_label: str, scores: List[int], reasons: Counter[str]) -> Dict[str, object]:
    n = len(scores)
    return {
        "name": name,
        "display_label": display_label,
        "episodes": n,
        "mean": round(statistics.mean(scores), 2),
        "std": round(statistics.stdev(scores), 2) if n > 1 else 0.0,
        "median": round(statistics.median(scores), 1),
        "min": int(min(scores)),
        "max": int(max(scores)),
        "win_rate_pct": round(100.0 * reasons["win"] / n, 1),
        "reasons": {k: int(v) for k, v in reasons.items()},
        "scores": scores,
    }


def eval_baseline_test(policy, display_label: str, seeds: List[int]) -> Dict[str, object]:
    env = SnakeEnv(
        grid_size=12,
        feature_mode="basic",
        starvation_multiplier=EVAL_STARV_MULT,
        starvation_min=EVAL_STARV_MIN,
    )
    scores: List[int] = []
    reasons: Counter[str] = Counter()

    for seed in seeds:
        env.reset(seed=seed)
        policy.reset(seed=seed)
        while not env.done:
            action = policy.select_action(env)
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                scores.append(int(info["score"]))
                reasons[str(info["reason"])] += 1

    return _summarize(policy.name, display_label, scores, reasons)


def load_dqn_checkpoint(ckpt_path: Path) -> Tuple[DoubleDQNAgent, str, int]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    extra = payload.get("extra", {})

    state_dim = int(cfg["state_dim"])
    hidden_dim = int(cfg["hidden_dim"])
    arch = str(cfg.get("arch", extra.get("arch", "mlp")))
    grid_size = int(extra.get("grid_size", 12))
    feature_mode = str(
        extra.get(
            "feature_mode",
            "maze" if state_dim == 25 else ("spatial" if state_dim == 19 else "basic"),
        )
    )

    agent = DoubleDQNAgent(
        state_dim=state_dim,
        action_dim=int(cfg["action_dim"]),
        hidden_dim=hidden_dim,
        arch=arch,
        device="cpu",
    )
    agent.online_net.load_state_dict(payload["online_state_dict"])
    agent.target_net.load_state_dict(payload["target_state_dict"])
    agent.online_net.eval()
    return agent, feature_mode, grid_size


def eval_dqn_test(
    name: str, display_label: str, ckpt_path: Path, seeds: List[int]
) -> Dict[str, object]:
    agent, feature_mode, grid_size = load_dqn_checkpoint(ckpt_path)
    env = SnakeEnv(
        grid_size=grid_size,
        feature_mode=feature_mode,
        starvation_multiplier=EVAL_STARV_MULT,
        starvation_min=EVAL_STARV_MIN,
    )

    scores: List[int] = []
    reasons: Counter[str] = Counter()

    for seed in seeds:
        state, _ = env.reset(seed=seed)
        while not env.done:
            action = agent.select_action(state, epsilon=0.0)
            state, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                scores.append(int(info["score"]))
                reasons[str(info["reason"])] += 1

    res = _summarize(name, display_label, scores, reasons)
    res["checkpoint"] = str(ckpt_path)
    return res


@torch.no_grad()
def eval_cnn_ppo_test(
    name: str, display_label: str, ckpt_path: Path, seeds: List[int], device: torch.device
) -> Dict[str, object]:
    model, _ = load_ppo_checkpoint(ckpt_path, device=device)
    model.eval()
    envs = [
        SnakeEnv(
            grid_size=12,
            feature_mode="basic",
            starvation_multiplier=EVAL_STARV_MULT,
            starvation_min=EVAL_STARV_MIN,
        )
        for _ in seeds
    ]
    for env, seed in zip(envs, seeds):
        env.reset(seed=seed)

    active = list(range(len(envs)))
    scores = [0] * len(envs)
    reasons: Counter[str] = Counter()

    while active:
        obs_arr = np.stack([get_egocentric_grid_obs(envs[i]) for i in active], axis=0)
        mask_arr = np.stack([get_action_mask(envs[i]) for i in active], axis=0)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(mask_arr, dtype=torch.bool, device=device)
        logits, _ = model(obs_t, action_mask=mask_t)
        actions = logits.argmax(dim=-1).cpu().numpy()

        still_active = []
        for idx, act in zip(active, actions):
            _, _, terminated, truncated, info = envs[idx].step(int(act))
            if terminated or truncated:
                scores[idx] = int(info["score"])
                reasons[str(info["reason"])] += 1
            else:
                still_active.append(idx)
        active = still_active

    res = _summarize(name, display_label, scores, reasons)
    res["checkpoint"] = str(ckpt_path)
    return res


@torch.no_grad()
def eval_hybrid_ppo_test(
    name: str, display_label: str, ckpt_path: Path, seeds: List[int], device: torch.device
) -> Dict[str, object]:
    model, _ = load_hybrid_checkpoint(ckpt_path, device=device)
    model.eval()
    envs = [
        SnakeEnv(
            grid_size=12,
            feature_mode="maze",
            starvation_multiplier=EVAL_STARV_MULT,
            starvation_min=EVAL_STARV_MIN,
        )
        for _ in seeds
    ]
    vec_states = [env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)]

    active = list(range(len(envs)))
    scores = [0] * len(envs)
    reasons: Counter[str] = Counter()

    while active:
        grid_arr = np.stack([get_egocentric_grid_obs(envs[i]) for i in active], axis=0)
        vec_arr = np.stack([vec_states[i] for i in active], axis=0)
        mask_arr = np.stack([get_action_mask(envs[i]) for i in active], axis=0)

        grid_t = torch.as_tensor(grid_arr, dtype=torch.float32, device=device)
        vec_t = torch.as_tensor(vec_arr, dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(mask_arr, dtype=torch.bool, device=device)
        logits, _ = model(grid_t, vec_t, action_mask=mask_t)
        actions = logits.argmax(dim=-1).cpu().numpy()

        still_active = []
        for idx, act in zip(active, actions):
            next_vec, _, terminated, truncated, info = envs[idx].step(int(act))
            vec_states[idx] = next_vec
            if terminated or truncated:
                scores[idx] = int(info["score"])
                reasons[str(info["reason"])] += 1
            else:
                still_active.append(idx)
        active = still_active

    res = _summarize(name, display_label, scores, reasons)
    res["checkpoint"] = str(ckpt_path)
    return res


def plot_full_comparison(results: List[Dict[str, object]], out_path: Path) -> None:
    labels = [r["display_label"] for r in results]
    means = [r["mean"] for r in results]
    stds = [r["std"] for r in results]
    wins = [r["win_rate_pct"] for r in results]

    palette = [
        "#9E9E9E",  # Random
        "#78909C",  # Greedy
        "#5C6BC0",  # M1 Basic DQN
        "#FFA726",  # BFS
        "#7E57C2",  # M4 v1 Scratch CNN
        "#AB47BC",  # M4 v2 Overfit BC CNN
        "#8E24AA",  # M4 v2.2 Fixed BC CNN
        "#26A69A",  # M2 Spatial DQN
        "#2E7D32",  # M3 Dueling Maze DQN
        "#00C853",  # M5 Hybrid Vision+Maze PPO
        "#455A64",  # Hamiltonian
    ]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.5, 9.2), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True
    )

    bars = ax1.bar(
        labels,
        means,
        yerr=stds,
        capsize=4,
        color=palette[: len(results)],
        edgecolor="black",
        linewidth=0.75,
        alpha=0.92,
    )
    ax1.axhline(
        CPP_REPO_REF_MEAN,
        color="#D32F2F",
        linestyle="--",
        linewidth=1.5,
        label="Reference C++ Repo (~35 avg after 3M games)",
    )
    for bar, mean_val in zip(bars, means):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(148.0, mean_val + 3.0),
            f"{mean_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )
    ax1.set_ylabel("Mean Score (Max = 141)", fontsize=11)
    ax1.set_title(
        "Complete 12×12 Snake RL Evolution — Held-Out Test Set (Seeds 1000–1199, 200 Games Each)",
        fontsize=13,
        fontweight="bold",
    )
    ax1.set_ylim(0, 162)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=9.5)

    # Bottom panel: Full-board Win Rate %
    wbars = ax2.bar(
        labels,
        wins,
        color=palette[: len(results)],
        edgecolor="black",
        linewidth=0.75,
        alpha=0.88,
    )
    for bar, w_val in zip(wbars, wins):
        if w_val > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                w_val + 2.5,
                f"{w_val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
            )
    ax2.set_ylabel("Full-Board Win % (141/141)", fontsize=10.5)
    ax2.set_ylim(0, 115)
    ax2.grid(axis="y", alpha=0.25)

    plt.xticks(fontsize=8.8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_score_distributions(selected: List[Tuple[Dict[str, object], str]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    bins = np.arange(0, 146, 5)

    for res, color in selected:
        ax.hist(
            res["scores"],
            bins=bins,
            alpha=0.52,
            color=color,
            edgecolor="white",
            label=(
                f"{res['name']} — Mean {res['mean']:.1f}, Med {res['median']:.0f}, "
                f"Win {res['win_rate_pct']:.1f}%"
            ),
        )

    ax.axvline(
        CPP_REPO_REF_MEAN,
        color="#D32F2F",
        linestyle="--",
        linewidth=1.5,
        label="Reference C++ Repo Avg (~35)",
    )
    ax.set_xlabel("Score (Apples Eaten, Max = 141)", fontsize=11)
    ax.set_ylabel("Number of Games (out of 200)", fontsize=11)
    ax.set_title(
        "Held-Out Score Distributions Across Key RL Generations (Seeds 1000–1199)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlim(0, 145)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    out_dir = Path("runs/final_report")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device("auto")

    print(
        f"Running unified 200-game held-out test suite on seeds 1000..1199 "
        f"(Device: {device} | Starvation: {EVAL_STARV_MULT}x free, min {EVAL_STARV_MIN})...\n"
    )
    t0 = time.perf_counter()

    results: List[Dict[str, object]] = []
    results.append(eval_baseline_test(RandomPolicy(), "Random", TEST_SEEDS))
    results.append(eval_baseline_test(GreedySafePolicy(), "Greedy\nSafe", TEST_SEEDS))

    dqn_specs = [
        ("M1_dqn_10feat", "M1: Basic\nDQN (10)", Path("runs/dqn_10feat_v1/best_model.pth")),
        ("M2_dqn_spatial", "M2: Spatial\nDQN (19)", Path("runs/dqn_spatial_v1/best_model.pth")),
        ("M3_dueling_maze", "M3: Dueling\nMaze (25)", Path("runs/dueling_maze_v1/best_model.pth")),
    ]
    cnn_specs = [
        ("M4_v1_cnn_scratch", "M4 v1:\nScratch CNN", Path("runs/cnn_ppo_v1/best_model.pth")),
        ("M4_v2_cnn_overfit", "M4 v2:\nBC Overfit", Path("runs/cnn_ppo_v2/best_model.pth")),
        ("M4_v2_2_cnn_fixed", "M4 v2.2:\nBC Fixed", Path("runs/cnn_ppo_v2_2/best_model.pth")),
    ]

    # Insert M1, BFS, M4s, M2, M3, M5, Hamiltonian in clean logical progression
    if dqn_specs[0][2].exists():
        results.append(eval_dqn_test(*dqn_specs[0], TEST_SEEDS))

    results.append(eval_baseline_test(BFSPolicy(), "BFS\nBaseline", TEST_SEEDS))

    for spec in cnn_specs:
        if spec[2].exists():
            results.append(eval_cnn_ppo_test(*spec, TEST_SEEDS, device=device))

    for spec in dqn_specs[1:]:
        if spec[2].exists():
            results.append(eval_dqn_test(*spec, TEST_SEEDS))

    hybrid_ckpt = Path("runs/hybrid_ppo_v1/best_model.pth")
    if hybrid_ckpt.exists():
        results.append(
            eval_hybrid_ppo_test(
                "M5_hybrid_ppo", "M5: Hybrid\nVision+Maze", hybrid_ckpt, TEST_SEEDS, device=device
            )
        )

    results.append(
        eval_baseline_test(HamiltonianPolicy(grid_size=12), "Hamiltonian\n(Upper Bnd)", TEST_SEEDS)
    )

    header = (
        f"{'Model / Policy':<20} | {'Mean':>6} | {'Std':>5} | {'Med':>5} | "
        f"{'Min':>3} | {'Max':>3} | {'Win%':>5} | Reasons"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<20} | {r['mean']:>6.2f} | {r['std']:>5.2f} | "
            f"{r['median']:>5.1f} | {r['min']:>3d} | {r['max']:>3d} | "
            f"{r['win_rate_pct']:>5.1f} | {r['reasons']}"
        )

    # Generate updated charts
    bar_path = out_dir / "full_5model_comparison.png"
    dist_path = out_dir / "full_5model_distributions.png"

    plot_full_comparison(results, bar_path)

    by_name = {r["name"]: r for r in results}
    dist_pick = []
    for k, col in (
        ("M1_dqn_10feat", "#5C6BC0"),
        ("M4_v2_2_cnn_fixed", "#8E24AA"),
        ("M3_dueling_maze", "#2E7D32"),
        ("M5_hybrid_ppo", "#00C853"),
    ):
        if k in by_name:
            dist_pick.append((by_name[k], col))
    if dist_pick:
        plot_score_distributions(dist_pick, dist_path)

    json_payload = {
        "test_seeds": "1000..1199 (200 games)",
        "starvation_rule": f"{EVAL_STARV_MULT}x free_cells, min {EVAL_STARV_MIN}",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": [{k: v for k, v in r.items() if k != "scores"} for r in results],
    }
    with open(out_dir / "final_5model_results.json", "w") as f:
        json.dump(json_payload, f, indent=2)

    md_lines = [
        "# Complete 5-Model Held-Out Test Results (12×12 Snake, Seeds 1000–1199, 200 Games)",
        f"_Unified evaluation rules: starvation = max({EVAL_STARV_MIN}, {EVAL_STARV_MULT} × free_cells)._",
        "",
        "| Model / Policy | Mean ± Std | Median | Min | Max | Win % (141/141) | End Reasons |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        md_lines.append(
            f"| {r['name']} | {r['mean']:.2f} ± {r['std']:.2f} | "
            f"{r['median']:.1f} | {r['min']} | {r['max']} | "
            f"**{r['win_rate_pct']:.1f}%** | `{r['reasons']}` |"
        )
    with open(out_dir / "final_5model_table.md", "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nDone in {time.perf_counter() - t0:.1f}s! Updated report saved in {out_dir}/:")
    print(f"  - {bar_path}")
    print(f"  - {dist_path}")
    print(f"  - {out_dir / 'final_5model_table.md'}")
    print(f"  - {out_dir / 'final_5model_results.json'}")


if __name__ == "__main__":
    main()

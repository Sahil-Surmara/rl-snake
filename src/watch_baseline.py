from __future__ import annotations

import argparse
import sys
import time

from baselines import (
    BFSPolicy,
    GreedySafePolicy,
    HamiltonianPolicy,
    RandomPolicy,
)
from snake_env import SnakeEnv


def build_policy(name: str, grid_size: int):
    if name == "random":
        return RandomPolicy()
    if name == "greedy_safe":
        return GreedySafePolicy()
    if name == "bfs":
        return BFSPolicy()
    if name == "hamiltonian":
        return HamiltonianPolicy(grid_size=grid_size)
    raise ValueError(f"Unknown policy: {name}")


def watch(policy_name: str, games: int, start_seed: int, fps: float) -> None:
    env = SnakeEnv(grid_size=12)
    policy = build_policy(policy_name, grid_size=12)
    delay = 1.0 / fps if fps > 0 else 0.0

    try:
        for game_idx in range(games):
            seed = start_seed + game_idx
            env.reset(seed=seed)
            policy.reset(seed=seed)

            while not env.done:
                # Clear screen and move cursor to top-left
                sys.stdout.write("\033[H\033[J")
                sys.stdout.write(
                    f"Policy: {policy_name} | Game {game_idx + 1}/{games} | Seed: {seed}\n"
                )
                sys.stdout.write(env.render_ascii() + "\n")
                sys.stdout.flush()

                if delay > 0:
                    time.sleep(delay)

                action = policy.select_action(env)
                _, _, terminated, truncated, info = env.step(action)

                if terminated or truncated:
                    sys.stdout.write("\033[H\033[J")
                    sys.stdout.write(
                        f"Policy: {policy_name} | Game {game_idx + 1}/{games} | Seed: {seed}\n"
                    )
                    sys.stdout.write(env.render_ascii() + "\n")
                    sys.stdout.write(
                        f"\nGAME OVER -> Reason: {info['reason']} | Final Score: {info['score']}\n"
                    )
                    sys.stdout.flush()
                    time.sleep(2.0)
    except KeyboardInterrupt:
        print("\nStopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a baseline policy play Snake in ASCII.")
    parser.add_argument(
        "--policy",
        choices=["random", "greedy_safe", "bfs", "hamiltonian"],
        default="bfs",
    )
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()

    watch(args.policy, args.games, args.seed, args.fps)


if __name__ == "__main__":
    main()

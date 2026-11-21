from __future__ import annotations

from collections import Counter, deque
import random
import statistics
import time
from typing import Dict, List, Optional, Tuple

from snake_env import (
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STRAIGHT,
    SnakeEnv,
)

ACTIONS = (ACTION_LEFT, ACTION_STRAIGHT, ACTION_RIGHT)


def _direction_to_action(
    current_dir: Tuple[int, int], target_dir: Tuple[int, int]
) -> int:
    for action in ACTIONS:
        if SnakeEnv._turn(current_dir, action) == target_dir:
            return action
    raise ValueError(
        f"Cannot turn from {current_dir} to {target_dir} in one relative action."
    )


def _safe_actions(env: SnakeEnv) -> List[int]:
    hx, hy = env.snake[0]
    safe = []
    for action in ACTIONS:
        dx, dy = SnakeEnv._turn(env.direction, action)
        nxt = (hx + dx, hy + dy)
        eats = env.food is not None and nxt == env.food
        if not env._would_collide(nxt, eats=eats):
            safe.append(action)
    return safe


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def reset(self, seed: int) -> None:
        self.rng.seed(seed)

    def select_action(self, env: SnakeEnv) -> int:
        return self.rng.choice(ACTIONS)


class GreedySafePolicy:
    """Picks the safe move that minimizes Manhattan distance to food."""

    name = "greedy_safe"

    def reset(self, seed: int) -> None:
        pass

    def select_action(self, env: SnakeEnv) -> int:
        safe = _safe_actions(env)
        if not safe:
            return ACTION_STRAIGHT
        if env.food is None:
            return safe[0]

        hx, hy = env.snake[0]
        fx, fy = env.food

        def score_action(action: int) -> Tuple[int, int]:
            dx, dy = SnakeEnv._turn(env.direction, action)
            nx, ny = hx + dx, hy + dy
            manhattan = abs(fx - nx) + abs(fy - ny)
            # Tie-breaker: prefer going straight
            tie = 0 if action == ACTION_STRAIGHT else 1
            return (manhattan, tie)

        return min(safe, key=score_action)


class BFSPolicy:
    """
    Replans shortest path to food every step using BFS that accounts for
    tail segments vacating along the path. Falls back to GreedySafe if no
    path to food exists.
    """

    name = "bfs"

    def __init__(self) -> None:
        self._fallback = GreedySafePolicy()

    def reset(self, seed: int) -> None:
        pass

    def select_action(self, env: SnakeEnv) -> int:
        if env.food is None:
            return ACTION_STRAIGHT

        hx, hy = env.snake[0]
        target = env.food
        snake_len = len(env.snake)
        grid_size = env.grid_size

        # Body segment at index idx (0=head, L-1=tail) vacates after (L - 1 - idx) steps
        # assuming no food is eaten before reaching target.
        release_step: Dict[Tuple[int, int], int] = {
            cell: (snake_len - 1 - idx) for idx, cell in enumerate(env.snake)
        }

        queue: deque[Tuple[int, int, int, int]] = deque()
        visited = {(hx, hy)}

        # Enqueue valid 1-step relative moves first (prevents 180-degree reversal)
        for action in ACTIONS:
            dx, dy = SnakeEnv._turn(env.direction, action)
            nx, ny = hx + dx, hy + dy
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            cell = (nx, ny)
            if cell == target:
                return action
            # At step 1, cell is blocked iff release_step[cell] >= 1
            if release_step.get(cell, 0) >= 1:
                continue
            visited.add(cell)
            queue.append((nx, ny, 1, action))

        neighbors = ((0, -1), (1, 0), (0, 1), (-1, 0))
        while queue:
            x, y, depth, first_action = queue.popleft()
            next_depth = depth + 1
            for dx, dy in neighbors:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                    continue
                cell = (nx, ny)
                if cell in visited:
                    continue
                if cell == target:
                    return first_action
                if release_step.get(cell, 0) >= next_depth:
                    continue
                visited.add(cell)
                queue.append((nx, ny, next_depth, first_action))

        return self._fallback.select_action(env)


class HamiltonianPolicy:
    """
    Follows a fixed Hamiltonian cycle aligned with SnakeEnv's starting pose
    (facing EAST along the center row). Requires an even grid_size >= 4.
    """

    name = "hamiltonian"

    def __init__(self, grid_size: int = 12) -> None:
        if grid_size < 4 or grid_size % 2 != 0:
            raise ValueError("HamiltonianPolicy requires an even grid_size >= 4.")
        self.grid_size = grid_size
        self.next_cell = self._build_cycle(grid_size)

    @staticmethod
    def _build_cycle(grid_size: int) -> Dict[Tuple[int, int], Tuple[int, int]]:
        # Base comb cycle:
        #   Row 0: (0,0) -> (1,0) -> ... -> (G-1,0)
        #   Even rows (y=2,4,...): (1,y) -> ... -> (G-1,y)  [EAST]
        #   Odd rows  (y=1,3,...): (G-1,y) -> ... -> (1,y)  [WEST]
        #   Col 0: (0,G-1) -> (0,G-2) -> ... -> (0,0)       [NORTH]
        order: List[Tuple[int, int]] = []
        for x in range(grid_size):
            order.append((x, 0))
        for y in range(1, grid_size):
            if y % 2 == 1:
                for x in range(grid_size - 1, 0, -1):
                    order.append((x, y))
            else:
                for x in range(1, grid_size):
                    order.append((x, y))
        for y in range(grid_size - 1, 0, -1):
            order.append((0, y))

        # Snake starts at row cy = grid_size // 2 facing EAST.
        # If cy is odd, flip vertically so row cy travels EAST.
        cy = grid_size // 2
        if cy % 2 == 1:
            order = [(x, grid_size - 1 - y) for (x, y) in order]

        assert len(order) == grid_size * grid_size
        assert len(set(order)) == grid_size * grid_size

        return {
            order[i]: order[(i + 1) % len(order)] for i in range(len(order))
        }

    def reset(self, seed: int) -> None:
        pass

    def select_action(self, env: SnakeEnv) -> int:
        hx, hy = env.snake[0]
        nx, ny = self.next_cell[(hx, hy)]
        return _direction_to_action(env.direction, (nx - hx, ny - hy))


def evaluate_policy(
    policy,
    seeds: List[int],
    grid_size: int = 12,
    starvation_multiplier: int = 4,
    starvation_min: int = 0,
    max_episode_steps: int = 20_000,
) -> Dict[str, object]:
    env = SnakeEnv(
        grid_size=grid_size,
        starvation_multiplier=starvation_multiplier,
        starvation_min=starvation_min,
        max_episode_steps=max_episode_steps,
    )

    scores: List[int] = []
    reasons: Counter[str] = Counter()
    total_steps = 0

    # Calibration stats for steps between apples (recorded right before eating)
    steps_to_apple: List[int] = []
    apple_free_ratios: List[float] = []

    t0 = time.perf_counter()

    for seed in seeds:
        env.reset(seed=seed)
        policy.reset(seed=seed)

        while not env.done:
            prev_steps_since_food = env.steps_since_food
            prev_free = max(1, env.num_cells - len(env.snake))

            action = policy.select_action(env)
            _, reward, terminated, truncated, info = env.step(action)
            total_steps += 1

            if reward == 1.0:
                taken = prev_steps_since_food + 1
                steps_to_apple.append(taken)
                apple_free_ratios.append(taken / prev_free)

            if terminated or truncated:
                scores.append(int(info["score"]))
                reasons[str(info["reason"])] += 1

    elapsed = time.perf_counter() - t0
    num_eps = len(seeds)

    return {
        "name": policy.name,
        "episodes": num_eps,
        "mean_score": statistics.mean(scores),
        "std_score": statistics.stdev(scores) if num_eps > 1 else 0.0,
        "median_score": statistics.median(scores),
        "min_score": min(scores),
        "max_score": max(scores),
        "win_rate_pct": 100.0 * reasons["win"] / num_eps,
        "reasons": dict(reasons),
        "max_steps_between_apples": max(steps_to_apple) if steps_to_apple else 0,
        "p99_steps_between_apples": (
            sorted(steps_to_apple)[int(0.99 * (len(steps_to_apple) - 1))]
            if steps_to_apple
            else 0
        ),
        "max_hunger_multiplier_used": (
            max(apple_free_ratios) if apple_free_ratios else 0.0
        ),
        "steps_per_sec": total_steps / elapsed if elapsed > 0 else 0.0,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    val_seeds = list(range(100))  # Locked validation split: 0..99
    policies = [
        RandomPolicy(),
        GreedySafePolicy(),
        BFSPolicy(),
        HamiltonianPolicy(grid_size=12),
    ]

    print("Evaluating baselines on VALIDATION seeds 0..99 (12x12, T = 4*(N-L)):\n")
    header = (
        f"{'Policy':<13} | {'Mean':>6} | {'Std':>5} | {'Med':>5} | "
        f"{'Min':>3} | {'Max':>3} | {'Win%':>5} | "
        f"{'MaxGap':>6} | {'MaxMult':>7} | {'Steps/s':>9} | Reasons"
    )
    print(header)
    print("-" * len(header))

    for policy in policies:
        res = evaluate_policy(policy, seeds=val_seeds)
        print(
            f"{res['name']:<13} | "
            f"{res['mean_score']:>6.2f} | "
            f"{res['std_score']:>5.2f} | "
            f"{res['median_score']:>5.1f} | "
            f"{res['min_score']:>3d} | "
            f"{res['max_score']:>3d} | "
            f"{res['win_rate_pct']:>5.1f} | "
            f"{res['max_steps_between_apples']:>6d} | "
            f"{res['max_hunger_multiplier_used']:>7.2f} | "
            f"{res['steps_per_sec']:>9.0f} | "
            f"{res['reasons']}"
        )


if __name__ == "__main__":
    main()

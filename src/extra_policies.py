from __future__ import annotations

import argparse
from collections import Counter, deque
import statistics
from typing import Dict, List, Optional, Tuple

import pygame

from play import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    ACCENT_RED,
    BG_DARK,
    BOARD_PX,
    HUD_H,
    PANEL_BG,
    PANEL_W,
    TEXT_MAIN,
    TEXT_MUTED,
    WIN_H,
    WIN_W,
    draw_board,
    draw_game_over_banner,
)
from snake_env import (
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STRAIGHT,
    NEIGHBORS_4,
    SnakeEnv,
)


def _build_aligned_cycle(grid_size: int) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], int]]:
    """
    Builds a Hamiltonian cycle on any even grid_size >= 6 oriented so the middle
    starting row (cy = grid_size // 2) moves EAST, matching SnakeEnv.reset().
    """
    if grid_size < 6 or grid_size % 2 != 0:
        raise ValueError("ShortcutHamiltonianPolicy requires an even grid_size >= 6.")

    raw_cycle: List[Tuple[int, int]] = [(0, y) for y in range(grid_size - 1, -1, -1)]
    for y in range(grid_size):
        if y % 2 == 0:
            raw_cycle.extend((x, y) for x in range(1, grid_size))
        else:
            raw_cycle.extend((x, y) for x in range(grid_size - 1, 0, -1))

    if (grid_size // 2) % 2 == 1:
        cycle = [(x, grid_size - 1 - y) for (x, y) in raw_cycle]
    else:
        cycle = raw_cycle

    index_map = {cell: idx for idx, cell in enumerate(cycle)}
    return cycle, index_map


class ShortcutHamiltonianPolicy:
    """
    'Cheat-Code' 100%-win policy with dynamic cycle shortcuts:
    Takes the largest safe shortcut toward the apple that stays strictly behind
    every body segment in cycle order, collapsing smoothly into full-board sweep late game.
    """

    name = "shortcut_hamiltonian"

    def __init__(self, grid_size: int = 12, stop_shortcut_fill: float = 0.82) -> None:
        self.grid_size = grid_size
        self.num_cells = grid_size * grid_size
        self.stop_shortcut_fill = stop_shortcut_fill
        self.cycle, self.idx = _build_aligned_cycle(grid_size)

    def reset(self, seed: int = 0) -> None:
        pass

    def _cyc_dist(self, a: int, b: int) -> int:
        return (b - a) % self.num_cells

    def select_action(self, env: SnakeEnv) -> int:
        hx, hy = env.snake[0]
        h_idx = self.idx[(hx, hy)]
        n = self.num_cells

        body_segs = list(env.snake)[1:]
        min_body_dist = min(self._cyc_dist(h_idx, self.idx[seg]) for seg in body_segs)

        food_dist = (
            self._cyc_dist(h_idx, self.idx[env.food])
            if env.food is not None
            else 1
        )
        allow_shortcuts = (len(env.snake) / float(n)) < self.stop_shortcut_fill

        best_action: Optional[int] = None
        best_jump = -1
        cycle_next_action: Optional[int] = None

        for act in (ACTION_LEFT, ACTION_STRAIGHT, ACTION_RIGHT):
            dx, dy = SnakeEnv._turn(env.direction, act)
            nxt = (hx + dx, hy + dy)
            eats = env.food is not None and nxt == env.food
            if env._would_collide(nxt, eats=eats):
                continue

            jump = self._cyc_dist(h_idx, self.idx[nxt])
            if jump == 1:
                cycle_next_action = act

            safety_margin = 3 if eats else 2
            if (
                allow_shortcuts
                and 1 < jump <= food_dist
                and jump <= (min_body_dist - safety_margin)
            ):
                if jump > best_jump:
                    best_jump = jump
                    best_action = act

        if best_action is not None:
            return best_action
        if cycle_next_action is not None:
            return cycle_next_action

        for act in (ACTION_STRAIGHT, ACTION_LEFT, ACTION_RIGHT):
            dx, dy = SnakeEnv._turn(env.direction, act)
            nxt = (hx + dx, hy + dy)
            eats = env.food is not None and nxt == env.food
            if not env._would_collide(nxt, eats=eats):
                return act
        return ACTION_STRAIGHT


class CompactFillerPolicy:
    """
    Non-hardcoded heuristic that prioritizes compact line/sector packing:
    keeps tail reachable, avoids creating isolated pockets/holes, hugs walls and
    body segments on equal-length paths, and advances monotonically toward the apple.
    """

    name = "compact_filler"

    def reset(self, seed: int = 0) -> None:
        pass

    def _evaluate_move(
        self, env: SnakeEnv, nxt: Tuple[int, int], eats: bool
    ) -> Tuple[float, ...]:
        g = env.grid_size
        n_cells = env.num_cells
        new_len = len(env.snake) + (1 if eats else 0)
        if new_len >= n_cells:
            return (1.0, 1.0, 1.0, 0.0, 1_000_000.0)

        vacating_tail = None if eats else env.snake[-1]
        new_tail = env.snake[-1] if eats else env.snake[-2]
        free_after = n_cells - new_len

        # 1. BFS flood-fill from nxt: connectivity, tail reachability, food/tail dists
        visited = bytearray(n_cells)
        sx, sy = nxt
        visited[sy * g + sx] = 1
        q = deque([(sx, sy, 0)])

        reachable = 0
        tail_ok = False
        food_dist: Optional[int] = 0 if eats else None
        tail_dist: Optional[int] = None

        while q:
            x, y, d = q.popleft()
            nd = d + 1
            for dx, dy in NEIGHBORS_4:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= g or ny < 0 or ny >= g:
                    continue
                cell = (nx, ny)
                if cell == new_tail:
                    tail_ok = True
                    if tail_dist is None:
                        tail_dist = nd
                    continue
                idx = ny * g + nx
                if visited[idx]:
                    continue
                if cell in env.occupied and cell != vacating_tail:
                    continue
                visited[idx] = 1
                reachable += 1
                if food_dist is None and env.food == cell:
                    food_dist = nd
                q.append((nx, ny, nd))

        # 2. Wall-and-Body hugging count (0..3)
        adj_solid = 0
        for dx, dy in NEIGHBORS_4:
            nx, ny = sx + dx, sy + dy
            if nx < 0 or nx >= g or ny < 0 or ny >= g:
                adj_solid += 1
            elif (nx, ny) in env.occupied and (nx, ny) != vacating_tail:
                adj_solid += 1

        # 3. Pocket / fragmentation count (0 for BOTH eating & non-eating if board stays connected)
        unreached_holes = max(0, free_after - reachable)
        no_holes = 1.0 if unreached_holes == 0 else 0.0
        fits_body = 1.0 if reachable >= new_len else 0.0

        fill_ratio = new_len / float(n_cells)
        edge_dist = min(sx, sy, g - 1 - sx, g - 1 - sy)

        if food_dist is not None and (tail_ok or fill_ratio < 0.35):
            # -10.0 per food step guarantees monotonic progress (max hugging bonus is 2.2*3 = 6.6 < 10.0),
            # while ties among shortest paths strictly hug walls & body segments tightly.
            score = (
                -10.0 * float(food_dist)
                + 2.2 * float(adj_solid)
                - 0.3 * float(edge_dist)
            )
        else:
            # Stall safely: stay far from tail while hugging tightly until a path opens
            t_d = float(tail_dist) if tail_dist is not None else 0.0
            score = (
                1.5 * t_d
                + 2.2 * float(adj_solid)
                - 0.3 * float(edge_dist)
            )

        return (
            1.0 if tail_ok else 0.0,
            no_holes,
            fits_body,
            -float(unreached_holes),
            score,
        )

    def select_action(self, env: SnakeEnv) -> int:
        hx, hy = env.snake[0]
        best_act: Optional[int] = None
        best_key: Optional[Tuple[float, ...]] = None

        for act in (ACTION_STRAIGHT, ACTION_LEFT, ACTION_RIGHT):
            dx, dy = SnakeEnv._turn(env.direction, act)
            nxt = (hx + dx, hy + dy)
            eats = env.food is not None and nxt == env.food
            if env._would_collide(nxt, eats=eats):
                continue

            key = self._evaluate_move(env, nxt, eats=eats)
            if best_key is None or key > best_key:
                best_key = key
                best_act = act

        return best_act if best_act is not None else ACTION_STRAIGHT


def benchmark(policy_name: str, grid_size: int, num_games: int, start_seed: int) -> None:
    policy = (
        ShortcutHamiltonianPolicy(grid_size=grid_size)
        if policy_name == "shortcut"
        else CompactFillerPolicy()
    )
    env = SnakeEnv(
        grid_size=grid_size,
        feature_mode="basic",
        starvation_multiplier=6,
        starvation_min=160,
        max_episode_steps=200_000,
    )

    scores: List[int] = []
    steps_list: List[int] = []
    reasons: Counter[str] = Counter()

    for seed in range(start_seed, start_seed + num_games):
        env.reset(seed=seed)
        policy.reset(seed=seed)
        while not env.done:
            act = policy.select_action(env)
            _, _, terminated, truncated, info = env.step(act)
            if terminated or truncated:
                scores.append(int(info["score"]))
                steps_list.append(int(info["total_steps"]))
                reasons[str(info["reason"])] += 1

    win_pct = 100.0 * reasons["win"] / num_games
    print(f"\n=== Benchmark: {policy.name} ({grid_size}x{grid_size}, {num_games} games) ===")
    print(f"Mean Score : {statistics.mean(scores):.2f} ± {statistics.stdev(scores) if len(scores) > 1 else 0.0:.2f}")
    print(f"Median     : {statistics.median(scores):.1f} | Min/Max: {min(scores)}/{max(scores)}")
    print(f"Win Rate   : {win_pct:.1f}% ({reasons['win']}/{num_games})")
    print(f"Avg Steps  : {statistics.mean(steps_list):.0f} steps/game")
    print(f"Reasons    : {dict(reasons)}")


def watch_live(policy_name: str, grid_size: int, seed: int, fps: int) -> None:
    policy = (
        ShortcutHamiltonianPolicy(grid_size=grid_size)
        if policy_name == "shortcut"
        else CompactFillerPolicy()
    )
    title = (
        "SHORTCUT HAMILTONIAN (Cheat Code)"
        if policy_name == "shortcut"
        else "COMPACT SECTOR-FILLER"
    )
    env = SnakeEnv(
        grid_size=grid_size,
        feature_mode="basic",
        starvation_multiplier=6,
        starvation_min=160,
        max_episode_steps=200_000,
    )

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption(f"RL Snake — {title}")
    clock = pygame.time.Clock()
    fonts = {
        "title": pygame.font.SysFont("menlo,consolas,monospace", 15, bold=True),
        "label": pygame.font.SysFont("menlo,consolas,monospace", 13, bold=True),
        "small": pygame.font.SysFont("menlo,consolas,monospace", 12),
        "tiny": pygame.font.SysFont("menlo,consolas,monospace", 11),
    }

    env.reset(seed=seed)
    policy.reset(seed=seed)
    paused = False
    running = True
    reason = "alive"

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    fps = min(240, fps + 10)
                elif event.key == pygame.K_MINUS:
                    fps = max(5, fps - 10)
                elif event.key == pygame.K_r:
                    env.reset(seed=seed)
                    policy.reset(seed=seed)
                    reason = "alive"
                elif event.key == pygame.K_n:
                    seed += 1
                    env.reset(seed=seed)
                    policy.reset(seed=seed)
                    reason = "alive"

        if not paused and not env.done:
            act = policy.select_action(env)
            _, _, terminated, truncated, info = env.step(act)
            if terminated or truncated:
                reason = str(info["reason"])

        screen.fill(BG_DARK)
        pygame.draw.rect(screen, (12, 14, 21), (0, 0, WIN_W, HUD_H))
        max_score = env.num_cells - 3
        hud1 = fonts["title"].render(
            f"{title} ({grid_size}x{grid_size})  |  Seed {seed}  |  Score: {env.score}/{max_score}  |  Steps: {env.total_steps}",
            True,
            TEXT_MAIN,
        )
        hud2 = fonts["tiny"].render(
            f"{'PAUSED' if paused else f'{fps} FPS'}  |  Space: Pause  |  +/-: Speed  |  R: Replay  |  N: Next Seed  |  ESC: Quit",
            True,
            TEXT_MUTED,
        )
        screen.blit(hud1, (16, 8))
        screen.blit(hud2, (16, 36))

        draw_board(screen, env)

        pygame.draw.rect(screen, PANEL_BG, (BOARD_PX, HUD_H, PANEL_W, BOARD_PX))
        pygame.draw.line(screen, (42, 48, 66), (BOARD_PX, HUD_H), (BOARD_PX, WIN_H), 1)
        x0 = BOARD_PX + 20
        y = HUD_H + 24

        if policy_name == "shortcut":
            lines = [
                ("Algorithm: Dynamic Shortcut Hamiltonian", ACCENT_GREEN),
                ("Type: Deterministic Graph Math (Not ML)", ACCENT_AMBER),
                ("", TEXT_MAIN),
                ("How it 'cheats' efficiently:", TEXT_MAIN),
                ("  1. Numbers every cell 0..N-1 in a cycle.", TEXT_MUTED),
                ("  2. Takes the biggest safe shortcut toward", TEXT_MUTED),
                ("     the apple without crossing its body.", TEXT_MUTED),
                ("  3. Collapses to full-board sweep above 82%", TEXT_MUTED),
                ("     fill -> 100% win rate, 3-4x faster.", TEXT_MUTED),
            ]
        else:
            lines = [
                ("Algorithm: Compact Sector / Wall-Filler", ACCENT_GREEN),
                ("Type: Local Heuristic Lookahead (Not ML)", ACCENT_AMBER),
                ("", TEXT_MAIN),
                ("Move priorities (no hardcoded loop):", TEXT_MAIN),
                ("  1. Keep moving tail reachable (safety).", TEXT_MUTED),
                ("  2. Zero isolated empty pockets / holes.", TEXT_MUTED),
                ("  3. Shortest safe path toward apple.", TEXT_MUTED),
                ("  4. Hug walls & own body to pack tightly.", TEXT_MUTED),
            ]

        lines += [
            ("", TEXT_MAIN),
            (f"Live Board Fill : {100.0 * len(env.snake) / env.num_cells:.1f}%", TEXT_MAIN),
            (f"Total Steps     : {env.total_steps}", TEXT_MAIN),
            (f"Steps Since Food: {env.steps_since_food}", TEXT_MAIN),
        ]

        for txt, col in lines:
            screen.blit(fonts["small"].render(txt, True, col), (x0, y))
            y += 24

        if env.done:
            draw_game_over_banner(screen, reason, env.score, max_score, fonts)

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extra Algorithmic Snake Policies.")
    parser.add_argument("--policy", choices=["shortcut", "compact"], default="shortcut")
    parser.add_argument("--mode", choices=["watch", "bench"], default="watch")
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--fps", type=int, default=40)
    args = parser.parse_args()

    if args.mode == "bench":
        benchmark(args.policy, args.grid_size, args.games, args.seed)
    else:
        watch_live(args.policy, args.grid_size, args.seed, args.fps)


if __name__ == "__main__":
    main()

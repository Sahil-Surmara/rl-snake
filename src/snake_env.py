from __future__ import annotations

from collections import deque
import random
from typing import Dict, Optional, Tuple
import numpy as np

# Actions (relative to current heading)
ACTION_LEFT = 0
ACTION_STRAIGHT = 1
ACTION_RIGHT = 2

# Directions in y-down grid: (dx, dy)
NORTH = (0, -1)
EAST = (1, 0)
SOUTH = (0, 1)
WEST = (-1, 0)

NEIGHBORS_4 = (NORTH, EAST, SOUTH, WEST)

HEAD_GLYPHS = {
    NORTH: "^",
    EAST: ">",
    SOUTH: "v",
    WEST: "<",
}

VALID_FEATURE_MODES = ("basic", "spatial", "maze")


class SnakeEnv:
    """Headless, deterministic Snake environment supporting basic, spatial, and maze features."""

    def __init__(
        self,
        grid_size: int = 12,
        starvation_multiplier: int = 4,
        starvation_min: int = 0,
        max_episode_steps: int = 20_000,
        feature_mode: str = "basic",
        starvation_enabled: bool = True,
        step_penalty: float = 0.0,
    ) -> None:
        if grid_size < 4:
            raise ValueError("grid_size must be at least 4.")
        if feature_mode not in VALID_FEATURE_MODES:
            raise ValueError(
                f"Invalid feature_mode '{feature_mode}'. Expected one of {VALID_FEATURE_MODES}."
            )

        self.grid_size = grid_size
        self.num_cells = grid_size * grid_size
        self.starvation_multiplier = starvation_multiplier
        self.starvation_min = starvation_min
        self.max_episode_steps = max_episode_steps
        self.feature_mode = feature_mode
        self.starvation_enabled = starvation_enabled
        self.step_penalty = float(step_penalty)

        self._all_cells = [
            (x, y) for y in range(grid_size) for x in range(grid_size)
        ]

        self.rng = random.Random()
        self.snake: deque[Tuple[int, int]] = deque()
        self.occupied: set[Tuple[int, int]] = set()
        self.direction: Tuple[int, int] = EAST
        self.food: Optional[Tuple[int, int]] = None

        self.score: int = 0
        self.total_steps: int = 0
        self.steps_since_food: int = 0
        self.done: bool = False

    def starvation_limit(self) -> int:
        free_cells = max(1, self.num_cells - len(self.snake))
        return max(self.starvation_min, self.starvation_multiplier * free_cells)

    def reset(
        self, seed: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        if seed is not None:
            self.rng.seed(seed)

        cx = self.grid_size // 2
        cy = self.grid_size // 2

        self.snake = deque([(cx, cy), (cx - 1, cy), (cx - 2, cy)])
        self.occupied = set(self.snake)
        self.direction = EAST

        self.score = 0
        self.total_steps = 0
        self.steps_since_food = 0
        self.done = False

        self.food = self._spawn_food()
        return self.get_state(), self._info(reason="reset")

    def _spawn_food(self) -> Optional[Tuple[int, int]]:
        empty_cells = [c for c in self._all_cells if c not in self.occupied]
        if not empty_cells:
            return None
        return self.rng.choice(empty_cells)

    @staticmethod
    def _turn(direction: Tuple[int, int], action: int) -> Tuple[int, int]:
        dx, dy = direction
        if action == ACTION_LEFT:
            return (dy, -dx)
        if action == ACTION_STRAIGHT:
            return (dx, dy)
        if action == ACTION_RIGHT:
            return (-dy, dx)
        raise ValueError(f"Invalid action: {action}. Expected 0, 1, or 2.")

    def _is_out_of_bounds(self, cell: Tuple[int, int]) -> bool:
        x, y = cell
        return not (0 <= x < self.grid_size and 0 <= y < self.grid_size)

    def _would_collide(self, cell: Tuple[int, int], eats: bool) -> bool:
        if self._is_out_of_bounds(cell):
            return True
        if cell not in self.occupied:
            return False
        if not eats and cell == self.snake[-1]:
            return False
        return True

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, object]]:
        if self.done:
            raise RuntimeError("Episode has ended. Call reset() before step().")

        new_dir = self._turn(self.direction, action)
        hx, hy = self.snake[0]
        new_head = (hx + new_dir[0], hy + new_dir[1])

        self.total_steps += 1
        self.steps_since_food += 1

        eats = self.food is not None and new_head == self.food

        if self._would_collide(new_head, eats=eats):
            self.done = True
            return (
                self.get_state(),
                -1.0,
                True,
                False,
                self._info(reason="collision"),
            )

        self.direction = new_dir
        if not eats:
            tail = self.snake.pop()
            self.occupied.remove(tail)

        self.snake.appendleft(new_head)
        self.occupied.add(new_head)

        terminated = False
        truncated = False
        reason = "alive"

        if eats:
            self.score += 1
            self.steps_since_food = 0
            reward = 1.0

            if len(self.snake) == self.num_cells:
                self.food = None
                terminated = True
                reason = "win"
            else:
                self.food = self._spawn_food()
        else:
            reward = self.step_penalty
            if self.starvation_enabled and self.steps_since_food >= self.starvation_limit():
                reward = -1.0
                terminated = True
                reason = "starvation"
            elif self.total_steps >= self.max_episode_steps:
                truncated = True
                reason = "truncation"

        self.done = terminated or truncated

        return (
            self.get_state(),
            reward,
            terminated,
            truncated,
            self._info(reason=reason),
        )

    def _ray_distance(self, direction: Tuple[int, int]) -> float:
        hx, hy = self.snake[0]
        dx, dy = direction
        tail = self.snake[-1]

        dist = 1
        while True:
            cell = (hx + dx * dist, hy + dy * dist)
            if self._is_out_of_bounds(cell):
                break
            if cell in self.occupied and not (dist == 1 and cell == tail):
                break
            dist += 1

        return dist / self.grid_size

    def _flood_fill_and_maze_dists(
        self, next_head: Tuple[int, int], eats: bool
    ) -> Tuple[float, float, float, float, float]:
        """
        Single BFS from next_head returning:
          - space_fit: min(reachable_empty / new_len, 1.0)
          - space_frac: reachable_empty / free_cells_after_move
          - tail_reachable: 1.0 if new_tail is adjacent to reachable space else 0.0
          - food_maze_prox: 1.0 - (shortest_path_to_food / max_dist) if reachable else 0.0
          - tail_maze_prox: 1.0 - (shortest_path_to_tail / max_dist) if reachable else 0.0
        """
        if self._would_collide(next_head, eats=eats):
            return 0.0, 0.0, 0.0, 0.0, 0.0

        g = self.grid_size
        snake_len = len(self.snake)
        new_len = snake_len + (1 if eats else 0)

        if new_len >= self.num_cells:
            return 1.0, 1.0, 1.0, 1.0, 1.0

        vacating_tail = None if eats else self.snake[-1]
        new_tail = self.snake[-1] if eats else self.snake[-2]
        free_after_move = self.num_cells - new_len
        max_dist = float(self.num_cells)

        visited = bytearray(self.num_cells)
        occupied = self.occupied

        sx, sy = next_head
        visited[sy * g + sx] = 1
        # queue entries: (x, y, dist_from_next_head)
        queue = deque([(sx, sy, 0)])

        reachable_empty = 0
        tail_reachable = False
        food_dist: Optional[int] = None
        tail_dist: Optional[int] = None

        if eats:
            food_dist = 0

        while queue:
            x, y, d = queue.popleft()
            nd = d + 1
            for dx, dy in NEIGHBORS_4:
                nx = x + dx
                ny = y + dy
                if nx < 0 or nx >= g or ny < 0 or ny >= g:
                    continue

                cell = (nx, ny)
                if cell == new_tail:
                    tail_reachable = True
                    if tail_dist is None:
                        tail_dist = nd
                    continue

                idx = ny * g + nx
                if visited[idx]:
                    continue

                if cell in occupied and cell != vacating_tail:
                    continue

                visited[idx] = 1
                reachable_empty += 1
                if food_dist is None and self.food == cell:
                    food_dist = nd
                queue.append((nx, ny, nd))

        space_fit = min(reachable_empty / float(new_len), 1.0)
        space_frac = reachable_empty / float(free_after_move)
        food_prox = max(0.0, 1.0 - (food_dist / max_dist)) if food_dist is not None else 0.0
        tail_prox = max(0.0, 1.0 - (tail_dist / max_dist)) if tail_dist is not None else 0.0

        return (
            space_fit,
            space_frac,
            1.0 if tail_reachable else 0.0,
            food_prox,
            tail_prox,
        )

    def get_state(self) -> np.ndarray:
        hx, hy = self.snake[0]
        dx, dy = self.direction

        dir_left = (dy, -dx)
        dir_straight = (dx, dy)
        dir_right = (-dy, dx)
        candidate_dirs = (dir_left, dir_straight, dir_right)

        dangers = []
        next_heads = []
        eats_flags = []
        for d in candidate_dirs:
            nxt = (hx + d[0], hy + d[1])
            eats_nxt = self.food is not None and nxt == self.food
            next_heads.append(nxt)
            eats_flags.append(eats_nxt)
            dangers.append(1.0 if self._would_collide(nxt, eats=eats_nxt) else 0.0)

        dist_left = self._ray_distance(dir_left)
        dist_straight = self._ray_distance(dir_straight)
        dist_right = self._ray_distance(dir_right)

        if self.food is not None:
            fx, fy = self.food
            rel_x = fx - hx
            rel_y = fy - hy
            scale = float(self.grid_size - 1)
            food_forward = (rel_x * dx + rel_y * dy) / scale
            food_right = (rel_x * (-dy) + rel_y * dx) / scale
        else:
            food_forward = 0.0
            food_right = 0.0

        length_ratio = len(self.snake) / float(self.num_cells)
        t_limit = self.starvation_limit()
        hunger_ratio = min(self.steps_since_food / float(t_limit), 1.0)

        features = [
            dangers[0],
            dangers[1],
            dangers[2],
            dist_left,
            dist_straight,
            dist_right,
            food_forward,
            food_right,
            length_ratio,
            hunger_ratio,
        ]

        if self.feature_mode in ("spatial", "maze"):
            fits, fracs, tails = [], [], []
            food_proxs, tail_proxs = [], []
            for nxt, eats_nxt in zip(next_heads, eats_flags):
                fit, frac, tail_ok, f_prox, t_prox = self._flood_fill_and_maze_dists(
                    nxt, eats=eats_nxt
                )
                fits.append(fit)
                fracs.append(frac)
                tails.append(tail_ok)
                food_proxs.append(f_prox)
                tail_proxs.append(t_prox)

            features.extend(fits)   # 10-12: min(area / L, 1.0)
            features.extend(fracs)  # 13-15: area / free_cells
            features.extend(tails)  # 16-18: tail_reachable

            if self.feature_mode == "maze":
                features.extend(food_proxs)  # 19-21: shortest-path proximity to food
                features.extend(tail_proxs)  # 22-24: shortest-path proximity to tail

        return np.array(features, dtype=np.float32)

    def get_grid_obs(self) -> np.ndarray:
        """
        Returns a (4, H, W) float32 grid tensor for CNN/Hybrid models:
          Ch 0: Head position (1.0)
          Ch 1: Body gradient (1.0 near neck -> 0.15 at tail)
          Ch 2: Food position (1.0)
          Ch 3: Hunger progress broadcast across board (hunger_ratio)
        """
        g = self.grid_size
        obs = np.zeros((4, g, g), dtype=np.float32)

        snake_list = list(self.snake)
        hx, hy = snake_list[0]
        obs[0, hy, hx] = 1.0

        n_body = len(snake_list) - 1
        if n_body > 0:
            for idx in range(1, len(snake_list)):
                bx, by = snake_list[idx]
                grad = 1.0 - 0.85 * ((idx - 1) / float(max(1, n_body - 1)))
                obs[1, by, bx] = max(0.15, grad)

        if self.food is not None:
            fx, fy = self.food
            obs[2, fy, fx] = 1.0

        t_limit = self.starvation_limit()
        hunger = min(1.0, self.steps_since_food / float(max(1, t_limit)))
        obs[3, :, :] = hunger
        return obs

    def _info(self, reason: str) -> Dict[str, object]:
        return {
            "score": self.score,
            "length": len(self.snake),
            "total_steps": self.total_steps,
            "steps_since_food": self.steps_since_food,
            "starvation_limit": self.starvation_limit(),
            "reason": reason,
        }

    def render_ascii(self) -> str:
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]

        if self.food is not None:
            fx, fy = self.food
            grid[fy][fx] = "*"

        for i, (x, y) in enumerate(self.snake):
            if i == 0:
                grid[y][x] = HEAD_GLYPHS[self.direction]
            elif i == len(self.snake) - 1:
                grid[y][x] = "t"
            else:
                grid[y][x] = "o"

        border = "+" + "-" * (self.grid_size * 2 + 1) + "+"
        lines = [border]
        for row in grid:
            lines.append("| " + " ".join(row) + " |")
        lines.append(border)
        lines.append(
            f"Score: {self.score} | Len: {len(self.snake)}/{self.num_cells} | "
            f"Steps: {self.total_steps} | Hunger: {self.steps_since_food}/{self.starvation_limit()}"
        )
        return "\n".join(lines)

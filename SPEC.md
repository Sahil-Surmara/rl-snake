# RL Snake — Locked Phase 1 Spec

## 1. Environment & Coordinates
- Grid: 12×12 (N = 144 cells), coordinates `(x, y)` with `x` = column (0..11 left→right), `y` = row (0..11 top→bottom, y-down).
- Directions `(dx, dy)`: NORTH `(0, -1)`, EAST `(1, 0)`, SOUTH `(0, 1)`, WEST `(-1, 0)`.
- Relative Actions (3):
  - `0 = LEFT` → `(dy, -dx)`
  - `1 = STRAIGHT` → `(dx, dy)`
  - `2 = RIGHT` → `(-dy, dx)`
- Start State: length `3`, body `[(6, 6), (5, 6), (4, 6)]` (head first), facing EAST `(1, 0)`.
- Score: apples eaten (`0` to `141`; winning length = `144`).
- Food Spawning: uniform random choice from the explicit list of empty cells (never retry-loop).
- Seeding: isolated `random.Random(seed)` per env instance (never global RNG).

## 2. Step Semantics (Exact Order)
1. Compute `new_dir` and `new_head`.
2. Compute `eats = (new_head == food)`.
3. Check collision: out-of-bounds OR `new_head` hits body — **excluding the tail tip when `eats` is False** (because the tail vacates on the same tick).
4. If collision → `terminated = True`, `reward = -1.0`.
5. Otherwise advance head, pop tail if not `eats`, and if `eats`: increment score, reset `steps_since_food = 0`, check win (`len == 144` → `terminated = True`), else spawn new food.
6. If not `eats`: check starvation `steps_since_food >= T`, where `T = max(starvation_min, starvation_multiplier * (N - L))` (default `multiplier = 4`, `min = 0`) → `terminated = True`, `reward = -1.0`.
7. Separate external watchdog: `total_steps >= max_episode_steps` (default `20000`) → `truncated = True`, `reward = 0.0`.
8. Compute `next_state` **after** all updates are finalized.

## 3. Rewards
- Eat apple: `+1.0`
- Alive non-eating step: `0.0`
- Collision or starvation: `-1.0`

## 4. State Vector (10 Egocentric Features, float32)
1–3. `danger_left`, `danger_straight`, `danger_right` ∈ `{0, 1}` (accounts for vacating tail)
4–6. `dist_left`, `dist_straight`, `dist_right` ∈ `(0, 1]` (ray distance to wall/body divided by `grid_size`)
7. `food_forward` ∈ `[-1, 1]` = `((fx - hx)*dx + (fy - hy)*dy) / (grid_size - 1)`
8. `food_right` ∈ `[-1, 1]` = `((fx - hx)*(-dy) + (fy - hy)*dx) / (grid_size - 1)`
9. `length_ratio` ∈ `(0, 1]` = `L / N`
10. `hunger_ratio` ∈ `[0, 1]` = `min(steps_since_food / T, 1.0)`

## 5. Evaluation Split (Locked Early)
- Validation seeds (model/checkpoint selection): `0..99`
- Held-out test seeds (final reporting only): `1000..1199`

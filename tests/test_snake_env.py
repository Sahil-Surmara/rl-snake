from collections import deque
import numpy as np
import pytest

from snake_env import (
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STRAIGHT,
    EAST,
    NORTH,
    SOUTH,
    WEST,
    SnakeEnv,
)


def _make_full_zigzag_path(grid_size: int) -> list[tuple[int, int]]:
    """Returns a valid 1-step-adjacent path visiting all grid_size^2 cells."""
    path = []
    for y in range(grid_size):
        xs = range(grid_size) if y % 2 == 0 else range(grid_size - 1, -1, -1)
        for x in xs:
            path.append((x, y))
    return path


def test_reset_determinism_and_defaults():
    env1 = SnakeEnv()
    s1, info1 = env1.reset(seed=123)

    env2 = SnakeEnv()
    s2, info2 = env2.reset(seed=123)

    assert np.array_equal(s1, s2)
    assert env1.food == env2.food
    assert info1["length"] == 3
    assert info1["score"] == 0
    assert info1["starvation_limit"] == 4 * (144 - 3)
    assert s1.shape == (10,)
    assert s1.dtype == np.float32


def test_tail_vacating_is_safe():
    """Moving into the current tail cell when NOT eating must succeed."""
    env = SnakeEnv()
    env.reset(seed=0)

    # 2x2 loop: head at (5,5) facing WEST, tail directly south at (5,6)
    env.snake = deque([(5, 5), (6, 5), (6, 6), (5, 6)])
    env.occupied = set(env.snake)
    env.direction = WEST
    env.food = (0, 0)

    # Turning LEFT from WEST moves SOUTH into (5,6) — the vacating tail
    state_before = env.get_state()
    assert state_before[0] == 0.0  # danger_left must be 0

    _, reward, terminated, truncated, info = env.step(ACTION_LEFT)
    assert not terminated
    assert not truncated
    assert reward == 0.0
    assert info["reason"] == "alive"
    assert env.snake[0] == (5, 6)
    assert len(env.snake) == 4
    assert len(env.occupied) == 4


def test_eating_keeps_tail_and_updates_next_state_after_growth():
    """Tail must NOT vacate when eating, and next_state must reflect post-eat board."""
    env = SnakeEnv()
    env.reset(seed=7)

    # Tail collision check helper: vacates only when eats=False
    tail = env.snake[-1]
    assert env._would_collide(tail, eats=False) is False
    assert env._would_collide(tail, eats=True) is True

    # Place food directly ahead of head (6,6) -> (7,6)
    env.food = (7, 6)
    env.steps_since_food = 10
    old_tail = env.snake[-1]

    next_state, reward, terminated, truncated, info = env.step(ACTION_STRAIGHT)

    assert reward == 1.0
    assert not terminated
    assert not truncated
    assert info["score"] == 1
    assert info["length"] == 4
    assert info["steps_since_food"] == 0
    assert old_tail in env.occupied  # tail stayed because snake grew
    assert env.food != (7, 6)  # food respawned elsewhere
    assert env.food not in env.occupied

    # Verify next_state was computed AFTER eat():
    # length_ratio = 4/144, hunger_ratio = 0, and food is not at (0, 0) relative to head
    assert np.isclose(next_state[8], 4 / 144, atol=1e-5)
    assert next_state[9] == 0.0
    assert not (next_state[6] == 0.0 and next_state[7] == 0.0)


def test_food_spawn_when_nearly_full_and_win():
    """With 143 cells occupied, food must spawn in the single empty cell and eating wins."""
    env = SnakeEnv(grid_size=12)
    env.reset(seed=0)

    path = _make_full_zigzag_path(12)
    last_empty = path[-1]  # (0, 11)
    # Reverse so head is at path[-2] = (1, 11) facing WEST toward (0, 11)
    env.snake = deque(reversed(path[:-1]))
    env.occupied = set(env.snake)
    env.direction = WEST
    env.score = 140

    spawned = env._spawn_food()
    assert spawned == last_empty

    env.food = spawned
    next_state, reward, terminated, truncated, info = env.step(ACTION_STRAIGHT)

    assert reward == 1.0
    assert terminated is True
    assert truncated is False
    assert info["reason"] == "win"
    assert info["length"] == 144
    assert info["score"] == 141
    assert env.food is None
    assert np.isclose(next_state[8], 1.0)
    assert next_state[6] == 0.0 and next_state[7] == 0.0


def test_wall_and_body_collisions():
    # Wall collision
    env = SnakeEnv()
    env.reset(seed=0)
    env.snake = deque([(11, 6), (10, 6), (9, 6)])
    env.occupied = set(env.snake)
    env.direction = EAST
    env.food = (0, 0)

    _, reward, terminated, truncated, info = env.step(ACTION_STRAIGHT)
    assert reward == -1.0
    assert terminated is True
    assert truncated is False
    assert info["reason"] == "collision"

    # Self-body collision (non-tail segment)
    env2 = SnakeEnv()
    env2.reset(seed=0)
    env2.snake = deque([(5, 5), (6, 5), (6, 6), (5, 6), (4, 6)])
    env2.occupied = set(env2.snake)
    env2.direction = WEST
    env2.food = (0, 0)

    # Turning LEFT moves SOUTH into (5,6), which is NOT the tail ((4,6) is tail)
    assert env2.get_state()[0] == 1.0
    _, reward, terminated, truncated, info = env2.step(ACTION_LEFT)
    assert reward == -1.0
    assert terminated is True
    assert truncated is False
    assert info["reason"] == "collision"


def test_starvation_terminates_with_penalty():
    env = SnakeEnv(grid_size=6, starvation_multiplier=1)
    env.reset(seed=0)
    # Place food out of the way and walk in a small 2x2 loop until starvation
    env.food = (0, 0)
    limit = env.starvation_limit()  # 1 * (36 - 3) = 33

    terminated = False
    for step_idx in range(1, limit + 1):
        # Repeated LEFT turns trace a safe 2x2 square around center
        state, reward, terminated, truncated, info = env.step(ACTION_LEFT)
        if step_idx < limit:
            assert not terminated
            assert not truncated
            assert reward == 0.0
            assert np.isclose(state[9], step_idx / limit, atol=1e-5)
        else:
            assert terminated is True
            assert truncated is False
            assert reward == -1.0
            assert info["reason"] == "starvation"
            assert state[9] == 1.0

    assert terminated is True


def test_external_truncation_watchdog():
    env = SnakeEnv(grid_size=6, starvation_multiplier=100, max_episode_steps=5)
    env.reset(seed=0)
    env.food = (0, 0)

    for _ in range(4):
        _, reward, terminated, truncated, _ = env.step(ACTION_LEFT)
        assert not terminated and not truncated and reward == 0.0

    _, reward, terminated, truncated, info = env.step(ACTION_LEFT)
    assert terminated is False
    assert truncated is True
    assert reward == 0.0
    assert info["reason"] == "truncation"


@pytest.mark.parametrize(
    "direction,expected_fwd,expected_right",
    [
        # Head at (5,5), food at (5,3) -> delta = (0, -2)
        (NORTH, 2 / 11, 0.0),   # straight ahead
        (EAST, 0.0, -2 / 11),   # to the left
        (SOUTH, -2 / 11, 0.0),  # behind
        (WEST, 0.0, 2 / 11),    # to the right
    ],
)
def test_egocentric_food_rotation(direction, expected_fwd, expected_right):
    env = SnakeEnv(grid_size=12)
    env.reset(seed=0)
    env.snake = deque([(5, 5), (4, 5), (3, 5)])
    env.occupied = set(env.snake)
    env.direction = direction
    env.food = (5, 3)

    state = env.get_state()
    assert np.isclose(state[6], expected_fwd, atol=1e-5)
    assert np.isclose(state[7], expected_right, atol=1e-5)


def test_step_after_done_raises():
    env = SnakeEnv()
    env.reset(seed=0)
    env.snake = deque([(11, 6), (10, 6), (9, 6)])
    env.occupied = set(env.snake)
    env.direction = EAST
    env.food = (0, 0)

    env.step(ACTION_STRAIGHT)
    with pytest.raises(RuntimeError):
        env.step(ACTION_STRAIGHT)

def test_spatial_mode_distinguishes_dead_end_pocket_from_open_space():
    """Turning into a closed 1-cell pocket must report tiny space and no tail reach."""
    env = SnakeEnv(grid_size=6, feature_mode="spatial")
    env.reset(seed=0)

    # Wall off top-left corner (0,0) as a 1-cell dead-end pocket using snake body:
    # Head at (1,0) facing NORTH? Better: head at (1,1) facing WEST -> LEFT=(1,2) open,
    # STRAIGHT=(0,1) leads into 2-cell corner [(0,1),(0,0)] closed off by body at (1,0),(1,1),(1,2)?
    # Construct cleanly on 6x6:
    # Body: head (1,0) facing WEST -> (0,0) is trapped because (0,1) is blocked by body!
    env.snake = deque([(1, 0), (1, 1), (0, 1), (0, 2), (1, 2)])
    env.occupied = set(env.snake)
    env.direction = WEST
    env.food = (5, 5)

    state = env.get_state()
    assert state.shape == (19,)

    # From (1,0) facing WEST:
    # - LEFT = SOUTH -> (1,1) [BODY COLLISION] -> fit=0, frac=0, tail=0
    # - STRAIGHT = WEST -> (0,0) [1-cell DEAD END: 0 empty exits!] -> fit=0, frac=0, tail=0
    # - RIGHT = NORTH -> (1,-1) [WALL COLLISION] -> fit=0, frac=0, tail=0
    assert state[0] == 1.0  # danger_left
    assert state[1] == 0.0  # danger_straight (safe this tick, dead next tick!)
    assert state[2] == 1.0  # danger_right
    assert state[11] == 0.0  # space_fit_straight == 0 (trapped!)
    assert state[14] == 0.0  # space_frac_straight == 0
    assert state[17] == 0.0  # tail_reach_straight == 0

    # Now face NORTH from (2,1) with body wall separating a small pocket on LEFT vs open RIGHT
    env.snake = deque([(2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (3, 5)])
    env.occupied = set(env.snake)
    env.direction = NORTH
    # Close off (2,0) isn't closed, so put head at (1,1) facing SOUTH:
    # Wait: test open board with head at (2,1) facing NORTH -> all 3 safe, tail at (3,5) reachable
    state2 = env.get_state()
    # LEFT=(1,1), STRAIGHT=(2,0), RIGHT=(3,1) all see open board and reach tail (3,5)
    assert state2[10] == 1.0 and state2[11] == 1.0 and state2[12] == 1.0
    assert state2[16] == 1.0 and state2[17] == 1.0 and state2[18] == 1.0


def test_spatial_mode_tail_chasing_loop_marks_tail_reachable():
    """In a 2x2 loop, stepping onto vacating tail must report tail_reachable = 1.0."""
    env = SnakeEnv(grid_size=6, feature_mode="spatial")
    env.reset(seed=0)
    env.snake = deque([(2, 2), (3, 2), (3, 3), (2, 3)])
    env.occupied = set(env.snake)
    env.direction = WEST
    env.food = (0, 0)

    # LEFT moves SOUTH into (2,3) which is the vacating tail; new_tail becomes (3,3) (adjacent!)
    state = env.get_state()
    assert state[0] == 0.0   # danger_left == 0
    assert state[16] == 1.0  # tail_reach_left == 1.0


def test_maze_mode_shape_and_grid_obs():
    env = SnakeEnv(grid_size=8, feature_mode="maze")
    state, _ = env.reset(seed=42)
    assert state.shape == (25,)
    assert np.all(np.isfinite(state))

    grid = env.get_grid_obs()
    assert grid.shape == (4, 8, 8)
    assert grid.dtype == np.float32
    assert np.sum(grid[0]) == 1.0  # one head
    assert np.sum(grid[2]) == 1.0  # one food

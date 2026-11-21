from baselines import (
    BFSPolicy,
    GreedySafePolicy,
    HamiltonianPolicy,
    RandomPolicy,
    evaluate_policy,
)


def test_hamiltonian_wins_12x12():
    res = evaluate_policy(HamiltonianPolicy(grid_size=12), seeds=[0, 1, 2])
    assert res["min_score"] == 141
    assert res["max_score"] == 141
    assert res["win_rate_pct"] == 100.0
    assert res["max_hunger_multiplier_used"] <= 1.0


def test_hamiltonian_wins_even_odd_center_grid():
    # grid_size=6 has odd center row cy=3 (tests vertical flip branch)
    res = evaluate_policy(HamiltonianPolicy(grid_size=6), seeds=[0, 1], grid_size=6)
    assert res["min_score"] == 33  # 36 - 3
    assert res["win_rate_pct"] == 100.0


def test_all_baselines_run_and_beat_random():
    seeds = list(range(10))
    rand_res = evaluate_policy(RandomPolicy(), seeds=seeds)
    greedy_res = evaluate_policy(GreedySafePolicy(), seeds=seeds)
    bfs_res = evaluate_policy(BFSPolicy(), seeds=seeds)

    assert greedy_res["mean_score"] > rand_res["mean_score"]
    assert bfs_res["mean_score"] > greedy_res["mean_score"]

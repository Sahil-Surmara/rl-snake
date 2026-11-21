import numpy as np
import torch

from dqn_agent import DoubleDQNAgent, ReplayBuffer


def test_replay_buffer_ring_overwrite_and_non_destructive_sample():
    buf = ReplayBuffer(capacity=5, state_dim=10, seed=42)
    for i in range(8):
        s = np.full(10, float(i), dtype=np.float32)
        buf.add(s, i % 3, float(i), s + 1.0, terminated=(i % 2 == 0))

    assert len(buf) == 5
    # Oldest 3 (0, 1, 2) must be overwritten; remaining rewards are {3, 4, 5, 6, 7}
    assert set(buf.rewards.tolist()) == {3.0, 4.0, 5.0, 6.0, 7.0}

    # Sampling must NOT delete elements from the buffer
    batch = buf.sample(batch_size=4)
    assert len(buf) == 5
    assert batch[0].shape == (4, 10)
    assert batch[1].shape == (4,)


def test_target_network_sync_schedule():
    agent = DoubleDQNAgent(
        state_dim=10,
        batch_size=4,
        min_buffer_size=4,
        target_update_freq=3,
        seed=0,
    )
    rng = np.random.default_rng(0)
    for _ in range(10):
        s = rng.normal(size=10).astype(np.float32)
        ns = rng.normal(size=10).astype(np.float32)
        agent.store_transition(s, int(rng.integers(0, 3)), 1.0, ns, terminated=False)

    # First 2 steps: online changes, target stays equal to initial weights
    init_target_w = agent.target_net.fc1.weight.detach().clone()
    agent.train_step()
    agent.train_step()
    assert torch.equal(agent.target_net.fc1.weight, init_target_w)
    assert not torch.equal(agent.online_net.fc1.weight, agent.target_net.fc1.weight)

    # Step 3: target syncs to match online
    agent.train_step()
    assert torch.equal(agent.online_net.fc1.weight, agent.target_net.fc1.weight)


def test_dqn_learns_simple_bandit_mapping():
    """Sanity check: agent must learn that action 2 gives +1 and actions 0,1 give -1."""
    agent = DoubleDQNAgent(
        state_dim=10,
        lr=3e-3,
        batch_size=32,
        min_buffer_size=32,
        target_update_freq=20,
        seed=7,
    )
    state = np.ones(10, dtype=np.float32)
    next_state = np.zeros(10, dtype=np.float32)

    for _ in range(60):
        for action, reward in ((0, -1.0), (1, -1.0), (2, 1.0)):
            agent.store_transition(state, action, reward, next_state, terminated=True)

    losses = []
    for _ in range(150):
        loss = agent.train_step()
        assert loss is not None and np.isfinite(loss)
        losses.append(loss)

    assert losses[-1] < losses[0]
    assert agent.select_action(state, epsilon=0.0) == 2


def test_checkpoint_save_and_load_roundtrip(tmp_path):
    agent1 = DoubleDQNAgent(state_dim=10, seed=123)
    ckpt = tmp_path / "test_model.pth"
    agent1.save(ckpt, extra={"val_mean": 42.5})

    agent2 = DoubleDQNAgent(state_dim=10, seed=999)
    loaded = agent2.load(ckpt)

    probe = torch.randn(4, 10)
    with torch.no_grad():
        q1 = agent1.online_net(probe)
        q2 = agent2.online_net(probe)

    assert torch.allclose(q1, q2)
    assert loaded["extra"]["val_mean"] == 42.5

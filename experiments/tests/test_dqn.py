"""Tests for the masked Double + Dueling DQN (research plan, section 13: the four mask places,
the Dueling mean over legal cells, and replay by index)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macro_rl.core import GridProblem, load_design  # noqa: E402
from macro_rl.dqn import (  # noqa: E402
    DQNAgent,
    DQNConfig,
    DuelingQNet,
    ReplayBuffer,
    double_dqn_target,
    linear_epsilon,
    masked_argmax,
)
from macro_rl.env import EnvConfig, MacroPlacementCore  # noqa: E402

CONFIG = EnvConfig(reward_mode="dense", reward_mu=336.33, reward_sigma=88.84, wire_channel=True)


@pytest.fixture(scope="module")
def problem():
    return GridProblem(load_design(CONFIG.chip_size))


def _env(problem):
    return MacroPlacementCore(CONFIG, problem=problem)


def _agent(problem, **kw):
    e = _env(problem)
    cfg = DQNConfig(n_envs=2, buffer_size=200, learning_starts=0, batch_size=8, **kw)
    return DQNAgent((e.num_channels, e.n, e.n), e.vec_dim, e.M, cfg)


def _midgame_obs(problem, steps=4, seed=0):
    """Observation after a few random legal moves (so the mask has illegal cells)."""
    env = _env(problem)
    obs, _ = env.reset()
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        obs, *_ = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
    return env, obs


# ----------------------------------------------------------------- (4) dueling mean
def test_dueling_mean_over_legal_cells(problem):
    torch.manual_seed(0)
    env, obs = _midgame_obs(problem)
    net = DuelingQNet(env.num_channels, env.vec_dim, env.M, n=env.n)
    grid, vec = torch.as_tensor(obs["grid"])[None], torch.as_tensor(obs["vec"])[None]
    mask = torch.as_tensor(env.action_masks())[None]
    assert 0 < mask.sum() < mask.numel()
    assert torch.equal(net.legal_mask(grid), mask)
    with torch.no_grad():
        q = net(grid, vec)
        adv, glob = net.backbone(grid, vec)
        v = float(net.value(glob)[0, 0])
    # the mean of Q over legal cells is exactly V(s)
    assert float(q[mask].mean()) == pytest.approx(v, abs=1e-4)
    # ...which would fail with a plain mean over all cells, since the two means differ here
    assert abs(float(adv[mask].mean()) - float(adv.mean())) > 1e-3


def test_dueling_terminal_state_is_finite(problem):
    env = _env(problem)
    net = DuelingQNet(env.num_channels, env.vec_dim, env.M, n=env.n)
    grid = torch.zeros(1, env.num_channels, env.n, env.n)  # no legal cell
    assert torch.isfinite(net(grid, torch.zeros(1, env.vec_dim))).all()


# ----------------------------------------------------------------- (1) and (2) acting
def test_exploration_and_greedy_only_pick_legal_cells(problem, monkeypatch):
    agent = _agent(problem)
    env, obs = _midgame_obs(problem)
    mask = env.action_masks()
    grid, vec, masks = obs["grid"][None], obs["vec"][None], mask[None]
    rng = np.random.default_rng(0)
    # (1) epsilon = 1: uniform over legal cells only
    picks = {int(agent.act(grid, vec, masks, 1.0, rng)[0]) for _ in range(300)}
    assert picks <= set(np.flatnonzero(mask)) and len(picks) > 10
    # (2) epsilon = 0: the highest Q is on an illegal cell, but it must not be chosen
    q = np.zeros((1, mask.size), dtype=np.float32)
    illegal, legal = np.flatnonzero(~mask)[0], np.flatnonzero(mask)
    q[0, illegal] = 100.0
    q[0, legal[3]] = 1.0
    monkeypatch.setattr(agent, "q_values", lambda g, v: q)
    assert int(agent.act(grid, vec, masks, 0.0, rng)[0]) == legal[3]


# ----------------------------------------------------------------- (3) target
def test_double_dqn_target_uses_next_mask_and_target_net():
    q_online = torch.tensor([[5.0, 1.0, 2.0], [0.0, 0.0, 3.0]])
    q_target = torch.tensor([[-7.0, 10.0, 20.0], [1.0, 2.0, 4.0]])
    next_mask = torch.tensor([[False, True, True], [True, True, True]])
    reward = torch.tensor([0.5, 1.0])
    done = torch.tensor([0.0, 1.0])
    y = double_dqn_target(q_online, q_target, next_mask, reward, done, gamma=1.0)
    # row 0: online argmax among legal {1, 2} is 2 (not the illegal 0); value from the target net = 20
    # row 1: done -> y = r
    assert y.tolist() == pytest.approx([20.5, 1.0])


def test_masked_argmax():
    q = torch.tensor([[9.0, 1.0, 2.0]])
    assert int(masked_argmax(q, torch.tensor([[False, True, True]]))[0]) == 2


# ----------------------------------------------------------------- replay by index
def test_replay_next_obs_is_next_step_of_same_env(problem):
    envs = [_env(problem) for _ in range(2)]
    e0 = envs[0]
    buf = ReplayBuffer(capacity=2 * 7, n_envs=2, grid_shape=(e0.num_channels, e0.n, e0.n), vec_dim=e0.vec_dim)
    rng = np.random.default_rng(0)
    obs = [e.reset()[0] for e in envs]
    history = {}  # transition id -> (env, grid, action, reward, done, next_grid, next_id)
    newest = {}
    for t in range(20):  # wraps the 7-slot segments several times
        grid = np.stack([o["grid"] for o in obs])
        vec = np.stack([o["vec"] for o in obs])
        ids = [2 * t + i for i in range(2)]
        vec[:, 0] = ids  # tag each stored transition with a unique id (float32-exact)
        acts, rews, dones = np.zeros(2, np.int64), np.zeros(2, np.float32), np.zeros(2, np.float32)
        for i, e in enumerate(envs):
            acts[i] = rng.choice(np.flatnonzero(e.action_masks()))
            obs[i], rews[i], term, _, _ = e.step(int(acts[i]))
            dones[i] = term
            if term:
                obs[i] = e.reset()[0]
            history[ids[i]] = (i, grid[i], acts[i], rews[i], dones[i], obs[i]["grid"], ids[i] + 2)
            newest[i] = ids[i]
        buf.add(grid, vec, acts, rews, dones)
    assert buf.size == 7 and buf.num_transitions == 14
    kept = {tid for tid in history if tid >= 2 * (20 - 7)}  # last 7 steps of each env
    sampled = set()
    for _ in range(50):
        s = buf.sample(16, rng)
        for j in range(16):
            tid = int(s["vec"][j, 0])
            assert tid in kept, "sampled transition not in the last 7 steps"
            assert tid not in newest.values(), "the newest slot (successor unknown) was sampled"
            env_i, g, a, r, d, next_g, next_id = history[tid]
            assert s["action"][j] == a and s["reward"][j] == pytest.approx(r) and s["done"][j] == d
            assert np.allclose(s["grid"][j], g, atol=1 / 510 + 1e-7)
            if not d:  # s' is the next step of the SAME environment
                assert np.allclose(s["next_grid"][j], next_g, atol=1 / 510 + 1e-7)
                assert int(s["next_vec"][j, 0]) == next_id
            sampled.add(tid)
    assert sampled == kept - set(newest.values())  # every other kept transition gets sampled


def test_replay_quantisation_error():
    buf = ReplayBuffer(capacity=4, n_envs=1, grid_shape=(1, 2, 2), vec_dim=1)
    g = np.array([[[[0.0, 1.0], [0.3337, 0.999]]]], dtype=np.float32)
    buf.add(g, np.zeros((1, 1)), np.zeros(1), np.zeros(1), np.zeros(1))
    buf.add(g, np.zeros((1, 1)), np.zeros(1), np.zeros(1), np.zeros(1))
    s = buf.sample(1, np.random.default_rng(0))
    assert np.max(np.abs(s["grid"][0] - g[0])) <= 1 / 510 + 1e-7
    assert s["grid"][0, 0, 0, 0] == 0.0 and s["grid"][0, 0, 0, 1] == 1.0


# ----------------------------------------------------------------- schedule and training
def test_linear_epsilon():
    cfg = DQNConfig()
    assert linear_epsilon(0, 1000, cfg) == 1.0
    assert linear_epsilon(150, 1000, cfg) == pytest.approx(0.525)
    assert linear_epsilon(300, 1000, cfg) == pytest.approx(0.05)
    assert linear_epsilon(999, 1000, cfg) == pytest.approx(0.05)


def test_update_changes_weights_and_syncs_target(problem):
    agent = _agent(problem, target_sync=3)
    envs = [_env(problem) for _ in range(2)]
    obs = [e.reset()[0] for e in envs]
    rng = np.random.default_rng(0)
    for _ in range(10):
        grid = np.stack([o["grid"] for o in obs])
        vec = np.stack([o["vec"] for o in obs])
        acts = agent.act(grid, vec, np.stack([e.action_masks() for e in envs]), 1.0, rng)
        r, d = np.zeros(2), np.zeros(2)
        for i, e in enumerate(envs):
            obs[i], r[i], term, _, _ = e.step(int(acts[i]))
            d[i] = term
            if term:
                obs[i] = e.reset()[0]
        agent.buffer.add(grid, vec, acts, r, d)
    before = [p.detach().clone() for p in agent.q.parameters()]
    for _ in range(2):
        info = agent.update(rng)
    assert np.isfinite(info["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.q.parameters()))
    # target lags until the 3rd update, then equals the online network
    assert any(not torch.equal(a, b) for a, b in zip(agent.q_target.parameters(), agent.q.parameters()))
    agent.update(rng)
    assert all(torch.equal(a, b) for a, b in zip(agent.q_target.parameters(), agent.q.parameters()))
    assert all(not p.requires_grad for p in agent.q_target.parameters())


def test_train_dqn_cli_smoke(tmp_path, monkeypatch):
    import train_dqn
    from macro_rl import runutil

    monkeypatch.setattr(runutil, "RESULTS_DIR", tmp_path)
    # --steps 200 is rounded up to whole PPO rollouts: 2 envs x 128 = 256 (same as train_ppo)
    args = ["--steps", "200", "--n-envs", "2", "--eval-every", "128", "--eval-samples", "2",
            "--final-samples", "2", "--learning-starts", "32", "--buffer-size", "200", "--exp", "t"]
    assert train_dqn.main(args) == 0
    out = tmp_path / "t" / "dqn_c1000_h1_s0"
    for name in ("config.json", "progress.csv", "model.pt", "eval.json"):
        assert (out / name).is_file(), name
    rows = (out / "progress.csv").read_text().strip().splitlines()
    assert [r.split(",")[0] for r in rows[1:]] == ["0", "128", "256"]

"""Tests for the numpy placement environment (no gymnasium needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macro_rl.core import GridProblem, legality_report, load_design  # noqa: E402
from macro_rl.env import EnvConfig, MacroPlacementCore  # noqa: E402
from model.costs import CostFunction  # noqa: E402

MU, SIGMA = 300.0, 80.0
PROBLEMS = {size: GridProblem(load_design(size)) for size in (1000.0, 450.0)}


def make_env(size=1000.0, **kw):
    cfg = EnvConfig(chip_size=size, reward_mu=MU, reward_sigma=SIGMA, **kw)
    return MacroPlacementCore(cfg, problem=PROBLEMS[size])


def run_episode(env, rng):
    obs, _ = env.reset()
    total, steps, info = 0.0, 0, {}
    observations = [obs]
    while True:
        a = int(rng.choice(np.flatnonzero(env.action_masks())))
        obs, r, term, trunc, info = env.step(a)
        observations.append(obs)
        total += r
        steps += 1
        assert not trunc
        if term:
            return total, steps, info, observations


@pytest.mark.parametrize("size", [1000.0, 450.0])
@pytest.mark.parametrize("mode", ["terminal", "dense"])
def test_return_matches_cost(size, mode):
    env = make_env(size, reward_mode=mode)
    rng = np.random.default_rng(0)
    cf = CostFunction(fast_mode=True)
    seen_success = False
    for _ in range(40):
        total, steps, info, _ = run_episode(env, rng)
        if info["success"]:
            seen_success = True
            assert steps == env.M
            p = env.problem.to_placement(env.placed)
            assert legality_report(env.problem.design, p)["legal"] == 1.0
            cost = cf.evaluate(env.problem.design, p).total
            assert info["fast_cost"] == pytest.approx(cost, rel=1e-9)
            assert total == pytest.approx((MU - cost) / SIGMA, rel=1e-9, abs=1e-9)
        else:
            assert total == pytest.approx(env.config.failure_return, abs=1e-9)
            assert steps < env.M
    assert seen_success


def test_dense_step_rewards_match_partial_cost():
    env = make_env(1000.0, reward_mode="dense")
    rng = np.random.default_rng(7)
    env.reset()
    prev = 0.0
    for k in range(env.M):
        a = int(rng.choice(np.flatnonzero(env.action_masks())))
        _, r, term, _, info = env.step(a)
        now = env.problem.partial_fast_cost(env.placed)
        expected = -(now - prev) / SIGMA + (MU / SIGMA if k == env.M - 1 else 0.0)
        assert r == pytest.approx(expected, rel=1e-9, abs=1e-9)
        prev = now
    assert term and info["success"]


def test_chip_size_mismatch_rejected():
    with pytest.raises(ValueError):
        MacroPlacementCore(EnvConfig(chip_size=450.0, reward_mu=MU, reward_sigma=SIGMA), problem=PROBLEMS[1000.0])


def test_wire_channel_contrast():
    env = make_env(1000.0, wire_channel=True)
    env.reset()
    rng = np.random.default_rng(8)
    for _ in range(4):
        env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
    obs = env._obs()
    wire = obs["grid"][env.M + 1].reshape(-1)[env.action_masks()]
    assert wire.min() == pytest.approx(0.0) and wire.max() == pytest.approx(1.0)


def test_failure_happens_on_dense_chip():
    env = make_env(450.0, reward_mode="dense")
    rng = np.random.default_rng(1)
    outcomes = [run_episode(env, rng)[2]["success"] for _ in range(60)]
    assert not all(outcomes), "expected some failures at 50% utilisation"


@pytest.mark.parametrize("wire", [False, True])
def test_observation_contents(wire):
    env = make_env(1000.0, wire_channel=wire)
    obs, _ = env.reset()
    assert obs["grid"].shape == (env.num_channels, env.n, env.n)
    assert obs["grid"].dtype == np.float32 and obs["vec"].dtype == np.float32
    assert obs["grid"].min() >= 0.0 and obs["grid"].max() <= 1.0
    np.testing.assert_array_equal(obs["grid"][env.M].reshape(-1).astype(bool), env.action_masks())
    assert obs["vec"][0] == 1.0 and obs["vec"][: env.M].sum() == 1.0
    rng = np.random.default_rng(2)
    for k in range(3):
        a = int(rng.choice(np.flatnonzero(env.action_masks())))
        obs, *_ = env.step(a)
        x, y = env.problem.anchor(a)
        np.testing.assert_array_equal(obs["grid"][k], env.problem.footprint(k, x, y))
        assert obs["vec"][k + 1] == 1.0
        np.testing.assert_array_equal(obs["grid"][env.M].reshape(-1).astype(bool), env.action_masks())
        if wire:
            wire_ch = obs["grid"][env.M + 1].reshape(-1)
            assert np.all(wire_ch[~env.action_masks()] == 1.0)
    # macros not yet placed have empty layers
    assert obs["grid"][3 : env.M].sum() == 0.0


def test_reset_is_deterministic_and_clears_state():
    env = make_env(1000.0, wire_channel=True)
    obs1, _ = env.reset()
    run_episode(env, np.random.default_rng(3))
    obs2, _ = env.reset()
    for key in obs1:
        np.testing.assert_array_equal(obs1[key], obs2[key])


def test_illegal_and_post_terminal_actions_raise():
    env = make_env(1000.0)
    env.reset()
    illegal = np.flatnonzero(~env.action_masks())
    assert illegal.size > 0
    with pytest.raises(ValueError):
        env.step(int(illegal[0]))
    with pytest.raises(ValueError):
        env.step(env.num_actions)
    run_episode(env, np.random.default_rng(4))
    with pytest.raises(RuntimeError):
        env.step(0)


def test_min_spacing_zero_allows_touching_but_not_overlap():
    strict = make_env(1000.0)
    relaxed = MacroPlacementCore(
        EnvConfig(chip_size=1000.0, reward_mu=MU, reward_sigma=SIGMA, min_spacing=0.0),
        problem=GridProblem(load_design(1000.0), min_spacing=0.0),
    )
    rng = np.random.default_rng(11)
    strict.reset()
    relaxed.reset()
    for _ in range(5):  # same random legal (strict) actions in both envs
        a = int(rng.choice(np.flatnonzero(strict.action_masks())))
        strict.step(a)
        relaxed.step(a)
    m_strict, m_relaxed = strict.action_masks(), relaxed.action_masks()
    assert np.all(m_relaxed[m_strict])  # relaxing never removes a legal cell
    assert m_relaxed.sum() > m_strict.sum()  # and here it adds some
    # every relaxed-only cell is overlap-free and in bounds
    for a in np.flatnonzero(m_relaxed & ~m_strict):
        trial = dict(relaxed.placed)
        trial[relaxed._k] = relaxed.problem.anchor(int(a))
        rep = legality_report(relaxed.problem.design, relaxed.problem.to_placement(trial))
        assert rep["overlap_area"] <= 1e-9 and rep["boundary_excess"] <= 1e-9


def test_min_spacing_mismatch_rejected():
    with pytest.raises(ValueError):
        MacroPlacementCore(
            EnvConfig(chip_size=1000.0, reward_mu=MU, reward_sigma=SIGMA, min_spacing=0.0), problem=PROBLEMS[1000.0]
        )


def test_config_validation():
    with pytest.raises(ValueError):
        MacroPlacementCore(EnvConfig(reward_mu=None, reward_sigma=1.0), problem=PROBLEMS[1000.0])
    with pytest.raises(ValueError):
        MacroPlacementCore(EnvConfig(reward_mu=1.0, reward_sigma=0.0), problem=PROBLEMS[1000.0])
    with pytest.raises(ValueError):
        MacroPlacementCore(EnvConfig(reward_mu=1.0, reward_sigma=1.0, reward_mode="x"), problem=PROBLEMS[1000.0])

"""Gymnasium API check; skipped when gymnasium is not installed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macro_rl.env import EnvConfig  # noqa: E402
from macro_rl.gym_env import MacroPlacementEnv  # noqa: E402


@pytest.mark.parametrize("wire", [False, True])
def test_gymnasium_episode_stays_in_spaces(wire):
    env = MacroPlacementEnv(EnvConfig(reward_mu=300.0, reward_sigma=80.0, wire_channel=wire))
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    terminated = False
    while not terminated:
        mask = env.action_masks()
        assert mask.shape == (env.action_space.n,)
        action = int(rng.choice(np.flatnonzero(mask)))
        assert env.action_space.contains(action)
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float) and not truncated

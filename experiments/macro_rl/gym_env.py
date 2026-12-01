"""Gymnasium wrapper around MacroPlacementCore (needs ``gymnasium``).

sb3-contrib's MaskablePPO picks up ``action_masks()`` automatically.
"""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .core import GridProblem
from .env import EnvConfig, MacroPlacementCore


class MacroPlacementEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig, problem: Optional[GridProblem] = None) -> None:
        super().__init__()
        self.core = MacroPlacementCore(config, problem=problem)
        c, n, v = self.core.num_channels, self.core.n, self.core.vec_dim
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(0.0, 1.0, shape=(c, n, n), dtype=np.float32),
                "vec": spaces.Box(0.0, 1.0, shape=(v,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Discrete(self.core.num_actions)

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        return self.core.reset()

    def step(self, action):
        return self.core.step(int(action))

    def action_masks(self) -> np.ndarray:
        return self.core.action_masks()

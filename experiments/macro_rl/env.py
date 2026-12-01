"""Sequential grid macro-placement environment (numpy only).

One episode places the 13 macros in a fixed order (largest area first). Each
step the agent picks one of n*n grid cells for the current macro's lower-left
corner; illegal cells (out of chip, overlap, spacing < 10 um) are masked.

Observation (dict of float32 arrays)
    grid: (C, n, n)
        channels 0..M-1  footprint of macro k if already placed, else zeros
        channel  M       legal-cell mask of the current macro
        channel  M+1     (optional, ``wire_channel``) fast-cost increase if the
                         current macro goes to that cell, min-max scaled over
                         the legal cells of this step (0 = best legal cell,
                         1 = worst); illegal cells are set to 1
    vec: (M + 2,)
        one-hot of the step index, then current macro width / W and height / H

Reward (all in units of the random-placement fast-cost std ``sigma``)
    terminal: 0 every step, (mu - C) / sigma when the episode succeeds
    dense:    -(C_t - C_{t-1}) / sigma each step, plus mu / sigma on success;
              the episode return equals the terminal mode's return
    failure:  if the next macro has no legal cell the episode ends and the
              return of the whole episode is exactly ``failure_return``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import copy
import json
from pathlib import Path

import numpy as np

from .core import GridProblem, load_design


@dataclass
class EnvConfig:
    chip_size: float = 1000.0
    grid: int = 20
    reward_mode: str = "terminal"  # "terminal" | "dense"
    reward_mu: Optional[float] = None  # mean fast cost of random placements
    reward_sigma: Optional[float] = None  # std of fast cost of random placements
    # Worst successful random placements score about -4 to -5 (baseline_check),
    # so failure must be clearly worse than any legal placement.
    failure_return: float = -10.0
    wire_channel: bool = False
    # Minimum rectangle distance between macros (um). 10 = PF22 rule; 0 = only
    # overlap is forbidden (the "relaxed" variant in the research plan).
    min_spacing: float = 10.0


def load_reward_norm(summary_json: Path, chip_size: float) -> Tuple[float, float]:
    """Read (mu, sigma) produced by experiments/baseline_check.py."""
    with open(summary_json, encoding="utf-8") as f:
        summary = json.load(f)
    norm = summary["chips"][f"{chip_size:g}"]["reward_norm"]
    if norm.get("mu") is None or norm.get("sigma") is None:
        raise ValueError(f"no usable reward_norm for chip {chip_size:g} in {summary_json}")
    return float(norm["mu"]), float(norm["sigma"])


class MacroPlacementCore:
    """Gym-style environment without a gymnasium dependency."""

    def __init__(self, config: EnvConfig, problem: Optional[GridProblem] = None) -> None:
        if config.reward_mode not in ("terminal", "dense"):
            raise ValueError(f"unknown reward_mode {config.reward_mode!r}")
        if config.reward_mu is None or config.reward_sigma is None or config.reward_sigma <= 0:
            raise ValueError("reward_mu and a positive reward_sigma are required (see baseline_check.py)")
        if config.min_spacing < 0:
            raise ValueError("min_spacing must be >= 0")
        self.config = config
        self.problem = (
            problem
            if problem is not None
            else GridProblem(load_design(config.chip_size), n=config.grid, min_spacing=config.min_spacing)
        )
        if self.problem.n != config.grid:
            raise ValueError("problem grid size does not match config.grid")
        if abs(self.problem.min_spacing - config.min_spacing) > 1e-12:
            raise ValueError("problem min_spacing does not match config.min_spacing")
        if abs(self.problem.W - config.chip_size) > 1e-9 or abs(self.problem.H - config.chip_size) > 1e-9:
            raise ValueError("problem chip size does not match config.chip_size")
        self.M = self.problem.num_macros
        self.n = self.problem.n
        self.num_actions = self.n * self.n
        self.num_channels = self.M + 1 + (1 if config.wire_channel else 0)
        self.vec_dim = self.M + 2
        self._placed: Dict[int, Tuple[float, float]] = {}
        self._layers = np.zeros((self.M, self.n, self.n), dtype=np.float32)
        self._k = 0
        self._mask = np.zeros(self.num_actions, dtype=bool)
        self._delta: Optional[np.ndarray] = None
        self._cost = 0.0  # fast cost of the current partial placement
        self._return = 0.0  # reward handed out so far this episode
        self._done = True

    # ----------------------------------------------------------------- API
    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        # The environment is deterministic; ``seed`` is accepted for API compatibility.
        self._placed = {}
        self._layers[:] = 0.0
        self._k = 0
        self._cost = 0.0
        self._return = 0.0
        self._done = False
        self._refresh_current()
        if not self._mask.any():
            raise RuntimeError("the first macro has no legal cell; grid/chip settings are inconsistent")
        return self._obs(), {"step": 0}

    def action_masks(self) -> np.ndarray:
        """Legal actions for the current macro (sb3-contrib MaskablePPO hook)."""
        return self._mask.copy()

    def clone(self) -> "MacroPlacementCore":
        """Independent copy of the episode state (the problem is shared, it is read-only)."""
        new = copy.copy(self)
        new._placed = dict(self._placed)
        new._layers = self._layers.copy()
        new._mask = self._mask.copy()
        new._delta = None if self._delta is None else self._delta.copy()
        return new

    @property
    def episode_return(self) -> float:
        """Reward handed out so far this episode (G_k in research plan 6.2)."""
        return self._return

    @property
    def done(self) -> bool:
        return self._done

    def observation(self) -> Dict[str, np.ndarray]:
        return self._obs()

    @property
    def current_delta(self) -> Optional[np.ndarray]:
        """Fast-cost increase of every cell for the current macro (None if not computed)."""
        return None if self._delta is None else self._delta.copy()

    def step(self, action: int):
        if self._done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        a = int(action)
        if not (0 <= a < self.num_actions) or not self._mask[a]:
            raise ValueError(f"illegal action {a} for macro index {self._k}")
        cfg = self.config
        k = self._k
        delta = float(self._delta[a]) if self._delta is not None else None
        x, y = self.problem.anchor(a)
        self._placed[k] = (x, y)
        self._layers[k] = self.problem.footprint(k, x, y)
        new_cost = self.problem.partial_fast_cost(self._placed)
        if delta is None:
            delta = new_cost - self._cost
        self._cost = new_cost
        self._k += 1

        reward = -delta / cfg.reward_sigma if cfg.reward_mode == "dense" else 0.0
        info: Dict[str, Any] = {"step": self._k, "placed": self._k}
        terminated = False

        if self._k == self.M:  # all macros placed
            terminated = True
            if cfg.reward_mode == "dense":
                reward += cfg.reward_mu / cfg.reward_sigma
            else:
                reward = (cfg.reward_mu - self._cost) / cfg.reward_sigma
            info.update(success=True, fast_cost=self._cost)
            self._mask[:] = False
            self._delta = None
        else:
            self._refresh_current()
            if not self._mask.any():  # next macro cannot be placed
                terminated = True
                reward = cfg.failure_return - self._return
                info.update(success=False, fast_cost=None, failed_macro=self.problem.order[self._k])

        self._return += reward
        self._done = terminated
        return self._obs(), float(reward), terminated, False, info

    # ----------------------------------------------------------------- helpers
    @property
    def placed(self) -> Dict[int, Tuple[float, float]]:
        return dict(self._placed)

    def _refresh_current(self) -> None:
        self._mask = self.problem.legal_mask(self._k, self._placed)
        if self.config.wire_channel or self.config.reward_mode == "dense":
            self._delta = self.problem.delta_cost_map(self._k, self._placed)
        else:
            self._delta = None

    def _obs(self) -> Dict[str, np.ndarray]:
        n = self.n
        grid = np.zeros((self.num_channels, n, n), dtype=np.float32)
        grid[: self.M] = self._layers
        vec = np.zeros(self.vec_dim, dtype=np.float32)
        # After a failure the failing macro is still "current": its mask channel
        # is all zeros, which is harmless for a terminal observation.
        if self._k < self.M:
            grid[self.M] = self._mask.reshape(n, n)
            if self.config.wire_channel and self._delta is not None and self._mask.any():
                legal_vals = self._delta[self._mask]
                lo, hi = float(legal_vals.min()), float(legal_vals.max())
                span = hi - lo
                wire = (self._delta - lo) / span if span > 1e-12 else np.zeros_like(self._delta)
                wire = np.where(self._mask, np.clip(wire, 0.0, 1.0), 1.0)
                grid[self.M + 1] = wire.reshape(n, n).astype(np.float32)
            vec[self._k] = 1.0
            vec[self.M] = self.problem.widths[self._k] / self.problem.W
            vec[self.M + 1] = self.problem.heights[self._k] / self.problem.H
        return {"grid": grid, "vec": vec}

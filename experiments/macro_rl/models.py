"""Load a trained run folder (config.json + model.pt) back into an inference score function."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .core import GridProblem, load_design
from .dqn import DuelingQNet
from .env import EnvConfig, MacroPlacementCore
from .networks import PlacementBackbone

PPO_PREFIX = "features_extractor.backbone."


def env_from_config(cfg: Dict) -> Tuple[EnvConfig, GridProblem]:
    config = EnvConfig(**cfg["env"])
    problem = GridProblem(load_design(config.chip_size), n=config.grid, min_spacing=config.min_spacing)
    return config, problem


def load_run(run_dir: Path, device: str = "cpu"):
    """Return (algo, config, problem, score_fn, run_config).

    PPO: score_fn returns policy logits; DQN: Q-values.
    """
    run_dir = Path(run_dir)
    with open(run_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    config, problem = env_from_config(cfg)
    env = MacroPlacementCore(config, problem=problem)
    width = int(cfg["network"]["width"])
    state = torch.load(run_dir / "model.pt", map_location=device, weights_only=True)

    if cfg["algo"] == "ppo":
        net = PlacementBackbone(grid_channels=env.num_channels, vec_dim=env.vec_dim, n=env.n, width=width)
        sub = {k[len(PPO_PREFIX):]: v for k, v in state.items() if k.startswith(PPO_PREFIX)}
        net.load_state_dict(sub)

        def forward(g, v):
            return net(g, v)[0]

    elif cfg["algo"] == "dqn":
        net = DuelingQNet(env.num_channels, env.vec_dim, env.M, n=env.n, width=width)
        net.load_state_dict(state["q"])
        forward = net
    else:
        raise ValueError(f"unknown algo {cfg['algo']!r}")
    net.to(device).eval()

    @torch.no_grad()
    def score_fn(grid: np.ndarray, vec: np.ndarray) -> np.ndarray:
        return forward(torch.as_tensor(grid, device=device), torch.as_tensor(vec, device=device)).cpu().numpy()

    return cfg["algo"], config, problem, score_fn, cfg

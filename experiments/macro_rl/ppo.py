"""MaskablePPO policy built on the shared CNN (research plan, section 4.2).

- features extractor = PlacementBackbone -> [400 cell scores | 64 global features]
- mlp_extractor splits that vector: latent_pi = cell scores, latent_vf = global features
- action_net = identity (the cell scores are the logits), value_net = Linear(64, 1)
- orthogonal init: hidden gain sqrt(2), last cell-head layer 0.01, value head 1
"""

from __future__ import annotations

from functools import partial
from typing import Tuple

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from .networks import PlacementBackbone


class PlacementExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict, width: int = 32) -> None:
        grid_shape = observation_space["grid"].shape  # (C, n, n)
        vec_dim = observation_space["vec"].shape[0]
        n = grid_shape[1]
        backbone = PlacementBackbone(grid_channels=grid_shape[0], vec_dim=vec_dim, n=n, width=width)
        super().__init__(observation_space, features_dim=n * n + backbone.global_dim)
        self.backbone = backbone
        self.num_cells = n * n

    def forward(self, observations) -> torch.Tensor:
        cells, glob = self.backbone(observations["grid"], observations["vec"])
        return torch.cat([cells, glob], dim=1)


class SplitLatent(nn.Module):
    """Split [cells | global] into (latent_pi, latent_vf) without extra layers."""

    def __init__(self, num_cells: int, global_dim: int) -> None:
        super().__init__()
        self.num_cells = num_cells
        self.latent_dim_pi = num_cells
        self.latent_dim_vf = global_dim

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, : self.num_cells]

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, self.num_cells :]


class PlacementPolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("features_extractor_class", PlacementExtractor)
        kwargs.setdefault("net_arch", [])
        if not kwargs.setdefault("share_features_extractor", True):
            raise ValueError("PlacementPolicy needs a shared features extractor")
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        fe = self.features_extractor
        self.mlp_extractor = SplitLatent(fe.num_cells, fe.backbone.global_dim)

    def _build(self, lr_schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            self.features_extractor.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.features_extractor.backbone.init_cell_output(0.01)
            self.value_net.apply(partial(self.init_weights, gain=1.0))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


def make_score_fn(model, device: str = "cpu"):
    """Score function (policy logits) for evaluate.run_episodes / beam search."""
    backbone = model.policy.features_extractor.backbone

    @torch.no_grad()
    def score_fn(grid: np.ndarray, vec: np.ndarray) -> np.ndarray:
        was_training = backbone.training
        backbone.eval()
        cells, _ = backbone(torch.as_tensor(grid, device=device), torch.as_tensor(vec, device=device))
        backbone.train(was_training)
        return cells.cpu().numpy()

    return score_fn

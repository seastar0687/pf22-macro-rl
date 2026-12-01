"""Shared CNN backbone for PPO and DQN (research plan, section 3).

Input:  grid (B, C, n, n) and vec (B, V) from the environment.
Output: cell scores (B, n*n), one per grid cell, and a global feature (B, 64).

PPO uses the cell scores as policy logits and the global feature for V(s);
DQN (Dueling) uses them as the advantage A(s, .) and for V(s).
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
from torch import nn


class ResBlock(nn.Module):
    """y = ReLU(x + Conv3x3(ReLU(Conv3x3(x))))."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.conv2(torch.relu(self.conv1(x))))


def global_pool(x: torch.Tensor) -> torch.Tensor:
    """(B, c, n, n) -> (B, 2c): spatial mean and max."""
    return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)


class GlobalPoolBias(nn.Module):
    """Add a learned function of the global (mean, max) summary to every cell (KataGo-style)."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.fc = nn.Linear(2 * c, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc(global_pool(x))[:, :, None, None]


class PlacementBackbone(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        vec_dim: int,
        n: int = 20,
        width: int = 32,
        num_blocks: int = 4,
        pool_after: Sequence[int] = (2, 4),
        global_dim: int = 64,
    ) -> None:
        super().__init__()
        if width % 2:
            raise ValueError("width must be even")
        self.n = n
        self.grid_channels = grid_channels
        self.vec_dim = vec_dim
        self.global_dim = global_dim
        in_ch = grid_channels + vec_dim + 2  # + tiled vec + 2 coordinate planes

        # CoordConv planes: x = (col + 0.5) / n, y = (row + 0.5) / n
        centres = (torch.arange(n, dtype=torch.float32) + 0.5) / n
        coords = torch.stack([centres[None, :].expand(n, n), centres[:, None].expand(n, n)])
        self.register_buffer("coords", coords, persistent=False)

        self.stem = nn.Conv2d(in_ch, width, 3, padding=1)
        layers = []
        for i in range(1, num_blocks + 1):
            layers.append(ResBlock(width))
            if i in pool_after:
                layers.append(GlobalPoolBias(width))
        self.body = nn.Sequential(*layers)
        self.cell_head = nn.Sequential(
            nn.Conv2d(width, width // 2, 1), nn.ReLU(), nn.Conv2d(width // 2, 1, 1)
        )
        self.global_head = nn.Sequential(nn.Linear(2 * width, global_dim), nn.ReLU())
        self.reset_parameters()

    # ------------------------------------------------------------------ init
    def reset_parameters(self, hidden_gain: float = math.sqrt(2.0)) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=hidden_gain)
                nn.init.zeros_(m.bias)

    def init_cell_output(self, gain: float) -> None:
        """Re-initialise the last layer of the cell head (PPO: 0.01, DQN: 1)."""
        last = self.cell_head[-1]
        nn.init.orthogonal_(last.weight, gain=gain)
        nn.init.zeros_(last.bias)

    # ------------------------------------------------------------------ forward
    def forward(self, grid: torch.Tensor, vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = grid.shape
        if c != self.grid_channels or h != self.n or w != self.n:
            raise ValueError(f"expected grid (B, {self.grid_channels}, {self.n}, {self.n}), got {tuple(grid.shape)}")
        if vec.shape != (b, self.vec_dim):
            raise ValueError(f"expected vec (B, {self.vec_dim}), got {tuple(vec.shape)}")
        tiled = vec[:, :, None, None].expand(b, self.vec_dim, self.n, self.n)
        coords = self.coords.to(grid.dtype)[None].expand(b, 2, self.n, self.n)
        x = torch.relu(self.stem(torch.cat([grid, tiled, coords], dim=1)))
        f = self.body(x)
        cells = self.cell_head(f).flatten(1)  # (B, n*n); index = row * n + col == action id
        return cells, self.global_head(global_pool(f))


def masked_fill_illegal(scores: torch.Tensor, mask: torch.Tensor, value: float = float("-inf")) -> torch.Tensor:
    """Set scores of illegal actions (mask == False) to ``value``."""
    return scores.masked_fill(~mask.bool(), value)

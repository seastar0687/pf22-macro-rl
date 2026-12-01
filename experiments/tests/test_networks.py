"""Tests for the shared CNN backbone (needs torch)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macro_rl.env import EnvConfig, MacroPlacementCore  # noqa: E402
from macro_rl.networks import PlacementBackbone, masked_fill_illegal  # noqa: E402


def test_shapes_and_param_count():
    net = PlacementBackbone(grid_channels=15, vec_dim=15)
    grid, vec = torch.rand(3, 15, 20, 20), torch.rand(3, 15)
    cells, glob = net(grid, vec)
    assert cells.shape == (3, 400) and glob.shape == (3, 64)
    n_params = sum(p.numel() for p in net.parameters())
    assert 80_000 < n_params < 110_000  # research plan: about 90k at width 32


def test_cell_index_matches_action_id():
    """Score index row*n+col must depend on the input around grid cell (row, col)."""
    torch.manual_seed(0)
    # no global pooling, one block: receptive field radius = 3 (stem + 2 convs)
    net = PlacementBackbone(grid_channels=2, vec_dim=1, n=20, width=8, num_blocks=1, pool_after=())
    grid = torch.rand(1, 2, 20, 20, requires_grad=True)
    vec = torch.rand(1, 1)
    row, col = 4, 13
    cells, _ = net(grid, vec)
    cells[0, row * 20 + col].backward()
    g = grid.grad[0].abs().sum(0)
    assert g[row, col] > 0
    rr, cc = np.nonzero(g.numpy() > 0)
    assert np.all(np.abs(rr - row) <= 3) and np.all(np.abs(cc - col) <= 3)


@pytest.mark.parametrize("pool_after, reaches", [((2, 4), True), ((), False)])
def test_global_pooling_sees_whole_board(pool_after, reaches):
    """Bottom-row scores can only depend on the top-right corner through global pooling.

    The local receptive field has radius 9 (stem + 8 convs), and row 0 is 19 rows
    away from row 19, so without pooling the gradient must be exactly zero.
    """
    torch.manual_seed(0)
    net = PlacementBackbone(grid_channels=2, vec_dim=1, width=32, pool_after=pool_after)
    grid = torch.rand(1, 2, 20, 20, requires_grad=True)
    cells, _ = net(grid, torch.rand(1, 1))
    cells[0, :10].sum().backward()  # row 0, columns 0..9
    corner = grid.grad[0, :, 19, 19].abs().sum()
    assert (corner > 0) == reaches


def test_coordinate_planes():
    net = PlacementBackbone(grid_channels=1, vec_dim=1, n=20)
    x_plane, y_plane = net.coords
    assert x_plane[0, 0] == pytest.approx(0.025) and x_plane[0, 19] == pytest.approx(0.975)
    assert y_plane[0, 0] == pytest.approx(0.025) and y_plane[19, 0] == pytest.approx(0.975)
    assert torch.all(x_plane[5] == x_plane[0]) and torch.all(y_plane[:, 5] == y_plane[:, 0])


def test_runs_on_env_observation():
    env = MacroPlacementCore(EnvConfig(reward_mu=300.0, reward_sigma=80.0, wire_channel=True))
    obs, _ = env.reset()
    net = PlacementBackbone(grid_channels=env.num_channels, vec_dim=env.vec_dim, n=env.n)
    cells, glob = net(torch.as_tensor(obs["grid"])[None], torch.as_tensor(obs["vec"])[None])
    masked = masked_fill_illegal(cells, torch.as_tensor(env.action_masks())[None])
    assert int(masked.argmax()) in set(np.flatnonzero(env.action_masks()))
    assert torch.isinf(masked[0, ~torch.as_tensor(env.action_masks())]).all()


def test_input_shape_checked():
    net = PlacementBackbone(grid_channels=14, vec_dim=15)
    with pytest.raises(ValueError):
        net(torch.rand(1, 15, 20, 20), torch.rand(1, 15))
    with pytest.raises(ValueError):
        net(torch.rand(1, 14, 20, 20), torch.rand(1, 14))

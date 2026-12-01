"""Masked Double + Dueling DQN (research plan, section 5.2).

The legal mask enters in four places:
  (1) exploration  - epsilon picks uniformly among legal cells         -> act()
  (2) selection    - argmax over legal cells only                      -> act(), masked_argmax
  (3) target       - Double-DQN a* = argmax over legal cells of s'      -> DQNAgent.update
  (4) dueling mean - mean of A over legal cells only                   -> DuelingQNet.forward

The legal mask of a state is channel ``mask_channel`` of its grid observation,
so the replay buffer gets mask(s) and mask(s') for free from the stored grids.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .networks import PlacementBackbone


# --------------------------------------------------------------------------- network
class DuelingQNet(nn.Module):
    def __init__(self, grid_channels: int, vec_dim: int, mask_channel: int, n: int = 20, width: int = 32) -> None:
        super().__init__()
        if not 0 <= mask_channel < grid_channels:
            raise ValueError("mask_channel out of range")
        self.mask_channel = mask_channel
        self.backbone = PlacementBackbone(grid_channels=grid_channels, vec_dim=vec_dim, n=n, width=width)
        self.value = nn.Linear(self.backbone.global_dim, 1)
        # output layers with gain 1 (plan 5.2); hidden layers keep the backbone's sqrt(2)
        self.backbone.init_cell_output(1.0)
        nn.init.orthogonal_(self.value.weight, gain=1.0)
        nn.init.zeros_(self.value.bias)

    def legal_mask(self, grid: torch.Tensor) -> torch.Tensor:
        return grid[:, self.mask_channel].flatten(1) > 0.5

    def forward(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        """Q(s, .) of shape (B, n*n). Q of illegal cells is finite but meaningless."""
        adv, glob = self.backbone(grid, vec)
        mask = self.legal_mask(grid).to(adv.dtype)
        # (4) dueling mean over legal cells only; a terminal state has no legal cell
        mean = (adv * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1.0)
        return self.value(glob) + adv - mean


def masked_argmax(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """argmax over legal cells; rows without a legal cell return 0."""
    return q.masked_fill(~mask, float("-inf")).argmax(dim=1)


def double_dqn_target(
    q_online_next: torch.Tensor,
    q_target_next: torch.Tensor,
    next_mask: torch.Tensor,
    reward: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """y = r + gamma (1 - done) Q_target(s', a*),  a* = argmax over legal cells of s' of Q_online (3)."""
    a_star = masked_argmax(q_online_next, next_mask)
    q_next = q_target_next.gather(1, a_star[:, None]).squeeze(1)
    return reward + gamma * (1.0 - done) * q_next


# --------------------------------------------------------------------------- replay
class ReplayBuffer:
    """Ring buffer with one segment per environment; s' is the next slot of the same segment.

    Grids are stored as uint8 (value * 255, rounded): 0/1 channels are exact, the hint
    channel loses at most 1/510. A slot's successor is valid unless it is the newest
    slot of its segment, which is therefore never sampled until the next write.
    """

    def __init__(self, capacity: int, n_envs: int, grid_shape: Tuple[int, ...], vec_dim: int) -> None:
        if capacity < 2 * n_envs:
            raise ValueError("capacity too small for the number of environments")
        self.n_envs = n_envs
        self.seg = capacity // n_envs
        self.grid = np.zeros((n_envs, self.seg, *grid_shape), dtype=np.uint8)
        self.vec = np.zeros((n_envs, self.seg, vec_dim), dtype=np.float32)
        self.action = np.zeros((n_envs, self.seg), dtype=np.int64)
        self.reward = np.zeros((n_envs, self.seg), dtype=np.float32)
        self.done = np.zeros((n_envs, self.seg), dtype=np.float32)
        self.pos = 0  # all segments advance in lockstep
        self.size = 0

    @property
    def num_transitions(self) -> int:
        return self.size * self.n_envs

    def add(self, grid: np.ndarray, vec: np.ndarray, action: np.ndarray, reward: np.ndarray, done: np.ndarray) -> None:
        """One vector step: arrays have a leading n_envs dimension; grid/vec are the pre-action observation."""
        p = self.pos
        self.grid[:, p] = np.rint(np.clip(grid, 0.0, 1.0) * 255.0).astype(np.uint8)
        self.vec[:, p] = vec
        self.action[:, p] = action
        self.reward[:, p] = reward
        self.done[:, p] = done
        self.pos = (p + 1) % self.seg
        self.size = min(self.size + 1, self.seg)

    def sample(self, batch_size: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        if self.size < 2:
            raise ValueError("not enough data to sample")
        env = rng.integers(0, self.n_envs, size=batch_size)
        oldest = (self.pos - self.size) % self.seg
        age = rng.integers(0, self.size - 1, size=batch_size)  # excludes the newest slot
        idx = (oldest + age) % self.seg
        nxt = (idx + 1) % self.seg
        return {
            "grid": self.grid[env, idx].astype(np.float32) / 255.0,
            "vec": self.vec[env, idx],
            "action": self.action[env, idx],
            "reward": self.reward[env, idx],
            "done": self.done[env, idx],
            "next_grid": self.grid[env, nxt].astype(np.float32) / 255.0,
            "next_vec": self.vec[env, nxt],
        }


# --------------------------------------------------------------------------- agent
@dataclass
class DQNConfig:
    n_envs: int = 8
    buffer_size: int = 100_000
    learning_starts: int = 5_000  # transitions
    batch_size: int = 64
    train_every: int = 1  # vector steps per update (1 vector step = n_envs transitions)
    lr: float = 1e-4
    gamma: float = 1.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.3
    target_sync: int = 1_000  # updates
    huber_delta: float = 1.0
    max_grad_norm: float = 10.0
    width: int = 32


def linear_epsilon(step: int, total: int, cfg: DQNConfig) -> float:
    horizon = max(1.0, cfg.eps_fraction * total)
    frac = min(1.0, step / horizon)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


class DQNAgent:
    def __init__(self, grid_shape, vec_dim: int, mask_channel: int, cfg: DQNConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        c, n, _ = grid_shape
        self.q = DuelingQNet(c, vec_dim, mask_channel, n=n, width=cfg.width).to(self.device)
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, cfg.n_envs, grid_shape, vec_dim)
        self.updates = 0

    def _t(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, device=self.device)

    @torch.no_grad()
    def q_values(self, grid: np.ndarray, vec: np.ndarray) -> np.ndarray:
        return self.q(self._t(grid), self._t(vec)).cpu().numpy()

    def act(self, grid: np.ndarray, vec: np.ndarray, masks: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
        """epsilon-greedy over legal cells, (1) and (2)."""
        q = self.q_values(grid, vec)
        actions = np.empty(len(masks), dtype=np.int64)
        for i, m in enumerate(masks):
            legal = np.flatnonzero(m)
            if legal.size == 0:
                raise ValueError("act() called on a state without legal actions")
            if rng.random() < eps:
                actions[i] = rng.choice(legal)
            else:
                actions[i] = legal[np.argmax(q[i, legal])]
        return actions

    def update(self, rng: np.random.Generator) -> Dict[str, float]:
        cfg = self.cfg
        b = {k: self._t(v) for k, v in self.buffer.sample(cfg.batch_size, rng).items()}
        q_sa = self.q(b["grid"], b["vec"]).gather(1, b["action"][:, None]).squeeze(1)
        with torch.no_grad():
            target = double_dqn_target(
                self.q(b["next_grid"], b["next_vec"]),
                self.q_target(b["next_grid"], b["next_vec"]),
                self.q.legal_mask(b["next_grid"]),
                b["reward"],
                b["done"],
                cfg.gamma,
            )
        loss = F.smooth_l1_loss(q_sa, target, beta=cfg.huber_delta)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.q.parameters(), cfg.max_grad_norm)
        self.optimizer.step()
        self.updates += 1
        if self.updates % cfg.target_sync == 0:
            self.sync_target()
        return {"loss": loss.item(), "grad_norm": grad_norm.item(), "q_mean": q_sa.detach().mean().item()}

    def sync_target(self) -> None:
        self.q_target.load_state_dict(self.q.state_dict())

    def score_fn(self, grid: np.ndarray, vec: np.ndarray) -> np.ndarray:
        """Q-values for evaluate.run_episodes and beam search."""
        return self.q_values(grid, vec)

    def state_dict(self) -> Dict[str, object]:
        return {"q": self.q.state_dict(), "q_target": self.q_target.state_dict(), "updates": self.updates}

    def load_state_dict(self, state: Dict[str, object], optimizer: Optional[dict] = None) -> None:
        self.q.load_state_dict(state["q"])
        self.q_target.load_state_dict(state["q_target"])
        self.updates = int(state["updates"])
        if optimizer is not None:
            self.optimizer.load_state_dict(optimizer)

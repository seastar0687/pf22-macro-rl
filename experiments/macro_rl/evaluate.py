"""Batched placement rollouts shared by PPO, DQN and the baselines (research plan, section 9).

A *score function* maps a batch of observations to one score per grid cell:
    score_fn(grid (B, C, n, n), vec (B, V)) -> scores (B, n*n)
PPO's scores are policy logits, DQN's are Q-values, the cost baseline uses
the negative immediate cost. Illegal cells are always masked here, so the
score function does not need to know about legality.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .env import EnvConfig, MacroPlacementCore
from .core import GridProblem

ScoreFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def masked_softmax(scores: np.ndarray, mask: np.ndarray, temperature: float) -> np.ndarray:
    """Probabilities over legal cells of softmax(scores / temperature); illegal cells get 0."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    z = np.where(mask, scores.astype(np.float64) / temperature, -np.inf)
    z -= z.max()
    p = np.exp(z)
    return p / p.sum()


def run_episodes(
    config: EnvConfig,
    problem: GridProblem,
    score_fn: ScoreFn,
    num_episodes: int,
    mode: str = "greedy",
    temperature: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> List[Dict]:
    """Play ``num_episodes`` episodes in lockstep and return one record per episode.

    mode="greedy": take the legal cell with the highest score (ties -> lowest index).
    mode="sample": sample from softmax(score / temperature) over legal cells.
    """
    if mode not in ("greedy", "sample"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "sample" and rng is None:
        raise ValueError("sampling needs an rng")
    envs = [MacroPlacementCore(config, problem=problem) for _ in range(num_episodes)]
    obs = [e.reset()[0] for e in envs]
    returns = np.zeros(num_episodes)
    actions: List[List[int]] = [[] for _ in range(num_episodes)]
    records: List[Optional[Dict]] = [None] * num_episodes
    active = list(range(num_episodes))
    while active:
        grid = np.stack([obs[i]["grid"] for i in active])
        vec = np.stack([obs[i]["vec"] for i in active])
        scores = np.asarray(score_fn(grid, vec))
        for row, i in enumerate(active):
            mask = envs[i].action_masks()
            if mode == "greedy":
                a = int(np.argmax(np.where(mask, scores[row], -np.inf)))
            else:
                a = int(rng.choice(mask.size, p=masked_softmax(scores[row], mask, temperature)))
            obs[i], r, term, _, info = envs[i].step(a)
            returns[i] += r
            actions[i].append(a)
            if term:
                records[i] = {
                    "success": bool(info["success"]),
                    "fast_cost": info.get("fast_cost"),
                    "return": float(returns[i]),
                    "actions": actions[i],
                }
        active = [i for i in active if records[i] is None]
    return records  # type: ignore[return-value]


def summarize(records: Sequence[Dict]) -> Dict[str, float]:
    costs = [r["fast_cost"] for r in records if r["success"]]
    return {
        "episodes": len(records),
        "success_rate": float(np.mean([r["success"] for r in records])) if records else float("nan"),
        "mean_return": float(np.mean([r["return"] for r in records])) if records else float("nan"),
        "mean_fast_cost": float(np.mean(costs)) if costs else float("nan"),
        "best_fast_cost": float(np.min(costs)) if costs else float("nan"),
    }


def evaluate_policy(
    config: EnvConfig,
    problem: GridProblem,
    score_fn: ScoreFn,
    num_sampled: int,
    temperature: float,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """E1 evaluation: one deterministic placement plus ``num_sampled`` sampled ones."""
    t0 = time.perf_counter()
    det = run_episodes(config, problem, score_fn, 1, mode="greedy")[0]
    out = {
        "det_success": float(det["success"]),
        "det_fast_cost": float(det["fast_cost"]) if det["success"] else float("nan"),
        "det_return": det["return"],
    }
    if num_sampled > 0:
        samp = summarize(run_episodes(config, problem, score_fn, num_sampled, "sample", temperature, rng))
        out.update({f"samp_{k}": v for k, v in samp.items() if k != "episodes"})
    out["eval_seconds"] = time.perf_counter() - t0
    return out

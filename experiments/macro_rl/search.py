"""Extension A: beam search and its controls (research plan, section 6).

Beam search keeps the B partial placements with the highest score and extends them
macro by macro. Three scorers share the same search code:

    "q"    DQN Q-value beam     rank G_k + Q(s_k, a),        G += r_k        (main method)
    "cost" cost beam            rank G_k + r_k(a),           G += r_k        (no learning; B = 1 is grid Greedy)
    "logp" PPO probability beam rank L_k + log pi(a | s_k),  L += log pi     (optional)

r_k(a) = -delta_k(a) / sigma is the environment's dense reward, so G_k = -C_k / sigma and
every candidate at step k estimates the same episode total (mu - C) / sigma.

Best-of-K controls (random / PPO sampling / DQN Boltzmann) sample K placements once and
report the best of the first K for every budget, so all budgets share one sample.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .core import GridProblem
from .env import EnvConfig, MacroPlacementCore
from .evaluate import run_episodes

ScoreFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
SCORERS = ("q", "cost", "logp")


def _log_softmax_masked(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = np.where(mask, logits.astype(np.float64), -np.inf)
    m = z.max()
    return z - (m + np.log(np.exp(z - m).sum()))


def beam_search(
    config: EnvConfig,
    problem: GridProblem,
    beam_width: int,
    scorer: str,
    score_fn: Optional[ScoreFn] = None,
    trace: Optional[List[List[List[int]]]] = None,
) -> Dict:
    """Run beam search; return the completed beam with the lowest fast cost.

    Returns a record like evaluate.run_episodes plus ``completed`` (number of finished
    placements whose cost was evaluated = the evaluation budget), ``dead_ends``
    (children dropped because the next macro had no room) and ``network_calls``.
    If ``trace`` is a list, the action prefixes of the live beams are appended after
    every step (for tests).
    """
    if scorer not in SCORERS:
        raise ValueError(f"unknown scorer {scorer!r}")
    if scorer in ("q", "logp") and score_fn is None:
        raise ValueError(f"scorer {scorer!r} needs a score_fn")
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if config.reward_mode != "dense":
        raise ValueError("beam search scores use the dense reward")

    t0 = time.perf_counter()
    root = MacroPlacementCore(config, problem=problem)
    root.reset()
    beams: List[MacroPlacementCore] = [root]
    acc = np.zeros(1)  # G (q, cost) or summed log-prob (logp)
    actions: List[List[int]] = [[]]
    completed: List[Dict] = []
    network_calls = 0
    dead_ends = 0

    for _ in range(problem.num_macros):
        if not beams:
            break
        masks = np.stack([b.action_masks() for b in beams])  # live beams always have a legal cell
        if scorer == "cost":
            deltas = np.stack([b.current_delta for b in beams])
            step_inc = -deltas / config.reward_sigma  # r_k(a) before the completion bonus
            rank = acc[:, None] + step_inc
        else:
            obs = [b.observation() for b in beams]
            scores = np.asarray(score_fn(np.stack([o["grid"] for o in obs]), np.stack([o["vec"] for o in obs])))
            network_calls += 1
            if scorer == "q":
                rank = acc[:, None] + scores
                step_inc = None  # G is updated with the true reward after stepping
            else:
                logp = np.stack([_log_softmax_masked(scores[i], masks[i]) for i in range(len(beams))])
                rank = acc[:, None] + logp
                step_inc = logp
        rank = np.where(masks, rank, -np.inf)

        flat = rank.ravel()
        legal_idx = np.flatnonzero(np.isfinite(flat))
        # top-B by score; ties -> smaller action index, then earlier beam
        beam_of, act_of = np.divmod(legal_idx, problem.n * problem.n)
        order = np.lexsort((beam_of, act_of, -flat[legal_idx]))

        # Walk candidates best-first until B children are kept. A child whose next
        # macro has no room is dropped and replaced by the next-best candidate.
        new_beams, new_acc, new_actions = [], [], []
        kept = 0
        for j in order:
            if kept >= beam_width:
                break
            bi, a = int(beam_of[j]), int(act_of[j])
            child = beams[bi].clone()
            _, _, term, _, info = child.step(a)
            child_actions = actions[bi] + [a]
            if scorer == "logp":
                child_acc = acc[bi] + step_inc[bi, a]
            else:
                child_acc = child.episode_return
            if term and not info["success"]:
                dead_ends += 1
                continue
            kept += 1
            if term:
                completed.append(
                    {"success": True, "fast_cost": info["fast_cost"], "return": child.episode_return,
                     "actions": child_actions}
                )
                continue
            new_beams.append(child)
            new_acc.append(child_acc)
            new_actions.append(child_actions)
        beams, acc, actions = new_beams, np.asarray(new_acc), new_actions
        if trace is not None:
            trace.append([list(x) for x in actions])

    seconds = time.perf_counter() - t0
    if not completed:
        return {"success": False, "fast_cost": None, "return": config.failure_return, "actions": [],
                "completed": 0, "dead_ends": dead_ends, "network_calls": network_calls, "seconds": seconds}
    best = min(completed, key=lambda r: (r["fast_cost"], r["actions"]))
    return dict(best, completed=len(completed), dead_ends=dead_ends, network_calls=network_calls, seconds=seconds)


def uniform_score_fn(num_cells: int) -> ScoreFn:
    """All-zero scores: sampling at temperature 1 is uniform over legal cells (random control)."""

    def score_fn(grid: np.ndarray, vec: np.ndarray) -> np.ndarray:
        return np.zeros((grid.shape[0], num_cells), dtype=np.float32)

    return score_fn


def best_of_k_curve(
    config: EnvConfig,
    problem: GridProblem,
    score_fn: ScoreFn,
    budgets: Sequence[int],
    temperature: float,
    rng: np.random.Generator,
) -> Dict:
    """Sample max(budgets) placements once; for each K report the best of the first K."""
    t0 = time.perf_counter()
    kmax = max(budgets)
    recs = run_episodes(config, problem, score_fn, kmax, "sample", temperature, rng)
    seconds = time.perf_counter() - t0
    costs = np.array([r["fast_cost"] if r["success"] else np.inf for r in recs])
    out = {}
    for k in budgets:
        i = int(np.argmin(costs[:k]))
        ok = np.isfinite(costs[i])
        out[int(k)] = {
            "success": bool(ok),
            "fast_cost": float(costs[i]) if ok else None,
            "actions": recs[i]["actions"] if ok else [],
            "success_rate": float(np.mean(np.isfinite(costs[:k]))),
            "completed": int(np.isfinite(costs[:k]).sum()),
            "seconds": seconds * k / kmax,  # pro-rated share of the batched sampling time
        }
    return out

"""Simulated annealing on the RL grid: the same-resolution control for E5.

PF22's SA moves macros in continuous coordinates; the RL places them on the n x n grid
(400 cells). This SA works on the RL's grid, so "RL vs SA" can be compared at the same
resolution. It copies PF22's ``simulated_annealing`` (Metropolis acceptance, exponential
cooling 10 -> 0.05, a one-macro move or, with probability 0.15, a swap of two macros, a
displacement that shrinks over the run, keep the best placement seen) with two changes:

- Every macro's lower-left corner stays on a grid anchor (``GridProblem.anchor``).
- A candidate is legal under exactly the RL action mask (``GridProblem.legal_mask``:
  inside the chip, no overlap, every pair >= min_spacing). An illegal candidate is
  rejected, as ``HardSpacingCost`` (+inf) does for the continuous run.

A move shifts one macro by (dr, dc) cells, each uniform in [-r, r], (0, 0) excluded,
with r = max(1, round(displacement / cell)); displacement shrinks from max_displacement
to min_displacement as in PF22. The r >= 1 floor keeps late moves from being no-ops on
the coarse grid. Like PF22, a candidate that leaves the chip is clamped back inside.
Every iteration costs one evaluation, legal or not (the continuous run counts the same way).
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from .core import GridProblem, Placement

Cells = Dict[int, Tuple[int, int]]  # macro index -> (row, col) of its lower-left corner


def cells_from_placement(problem: GridProblem, placement: Placement, tol: float = 1e-6) -> Cells:
    """Grid cells of a placement whose corners all sit on grid anchors; ValueError otherwise."""
    cells: Cells = {}
    for k, name in enumerate(problem.order):
        x, y = placement.get_pos(name)
        col, row = round(x / problem.cell_w), round(y / problem.cell_h)
        if not (0 <= row < problem.n and 0 <= col < problem.n) or \
                abs(col * problem.cell_w - x) > tol or abs(row * problem.cell_h - y) > tol:
            raise ValueError(f"{name} at ({x}, {y}) is not on a {problem.n} x {problem.n} grid anchor")
        cells[k] = (row, col)
    return cells


def anchors(problem: GridProblem, cells: Cells) -> Dict[int, Tuple[float, float]]:
    return {k: (float(problem.xs[c]), float(problem.ys[r])) for k, (r, c) in cells.items()}


def max_cells(problem: GridProblem) -> Tuple[np.ndarray, np.ndarray]:
    """Largest row / col per macro that keeps it inside the chip (PF22's clamp_to_chip on the grid)."""
    eps = 1e-9
    max_c = np.floor((problem.W - problem.widths) / problem.cell_w + eps).astype(int)
    max_r = np.floor((problem.H - problem.heights) / problem.cell_h + eps).astype(int)
    if (max_c < 0).any() or (max_r < 0).any():
        raise ValueError("a macro is larger than the chip")
    return np.minimum(max_r, problem.n - 1), np.minimum(max_c, problem.n - 1)


def is_legal_cell(problem: GridProblem, cells: Cells, k: int) -> bool:
    """Is macro k's cell legal given every other macro (the RL action mask, all others placed)?"""
    others = anchors(problem, {j: rc for j, rc in cells.items() if j != k})
    r, c = cells[k]
    return bool(problem.legal_mask(k, others)[r * problem.n + c])


def is_legal(problem: GridProblem, cells: Cells) -> bool:
    return all(is_legal_cell(problem, cells, k) for k in cells)


def grid_cost(problem: GridProblem, cells: Cells) -> float:
    """Fast cost of a complete legal grid placement (equals PF22's fast cost; see test_core)."""
    return problem.partial_fast_cost(anchors(problem, cells))


def grid_simulated_annealing(
    problem: GridProblem,
    start: Cells,
    iterations: int = 30000,
    initial_temperature: float = 10.0,
    final_temperature: float = 0.05,
    max_displacement: float = 80.0,
    min_displacement: float = 5.0,
    swap_probability: float = 0.15,
    seed: Optional[int] = 0,
    history_every: int = 500,
) -> Tuple[Cells, List[float], Dict]:
    """Returns (best cells, best-cost history, extra). History: start, then every
    ``history_every`` iterations and after the last one (PF22's layout)."""
    if sorted(start) != list(range(problem.num_macros)):
        raise ValueError("start must place every macro")
    if not is_legal(problem, start):
        raise ValueError("start breaks the grid legality rules")
    rng = random.Random(seed)
    max_r, max_c = max_cells(problem)
    cell = min(problem.cell_w, problem.cell_h)

    current = dict(start)
    current_cost = grid_cost(problem, current)
    best, best_cost = dict(current), current_cost
    history = [best_cost]
    accepted = rejected_illegal = 0

    for it in range(1, iterations + 1):
        t_ratio = it / max(1, iterations)
        temperature = initial_temperature * ((final_temperature / initial_temperature) ** t_ratio)
        displacement = max_displacement * ((min_displacement / max_displacement) ** t_ratio)

        cand = dict(current)
        if problem.num_macros >= 2 and rng.random() < swap_probability:
            a, b = rng.sample(range(problem.num_macros), 2)
            cand[a], cand[b] = current[b], current[a]
            moved = (a, b)
        else:
            k = rng.randrange(problem.num_macros)
            radius = max(1, round(displacement / cell))
            dr = dc = 0
            while dr == 0 and dc == 0:
                dr, dc = rng.randint(-radius, radius), rng.randint(-radius, radius)
            r, c = current[k]
            cand[k] = (r + dr, c + dc)
            moved = (k,)
        for k in moved:  # clamp inside the chip, like PF22's clamp_to_chip
            r, c = cand[k]
            cand[k] = (min(max(r, 0), int(max_r[k])), min(max(c, 0), int(max_c[k])))

        if all(is_legal_cell(problem, cand, k) for k in moved):
            cand_cost = grid_cost(problem, cand)
            delta = cand_cost - current_cost
            if delta <= 0 or (temperature > 1e-12 and rng.random() < math.exp(-delta / temperature)):
                current, current_cost = cand, cand_cost
                accepted += 1
                if current_cost < best_cost:
                    best, best_cost = dict(current), current_cost
        else:
            rejected_illegal += 1

        if it % history_every == 0 or it == iterations:
            history.append(best_cost)

    extra = {
        "iterations": iterations,
        "accepted_moves": accepted,
        "acceptance_rate": accepted / max(1, iterations),
        "rejected_illegal": rejected_illegal,
    }
    return best, history, extra

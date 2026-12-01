"""Correctness tests for the shared grid core.

Run from the project root:  python3 -m pytest experiments/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macro_rl.core import GridProblem, legality_report, load_design, random_rollout  # noqa: E402
from model.costs import CostFunction  # noqa: E402
from model.rules import total_rule_penalty  # noqa: E402

SIZES = [1000.0, 450.0]


@pytest.fixture(scope="module", params=SIZES)
def problem(request):
    return GridProblem(load_design(request.param))


def _brute_force_legal(problem, k, placed, action):
    trial = dict(placed)
    trial[k] = problem.anchor(action)
    sub = problem.to_placement(trial)
    rep = legality_report(problem.design, sub, min_spacing=problem.min_spacing)
    # legality_report counts unplaced macros as "missing"; only constraints matter here.
    ok = rep["overlap_area"] <= 1e-9 and rep["boundary_excess"] <= 1e-9
    if problem.min_spacing > 0:
        ok = ok and rep["spacing_violations"] == 0
    return ok


@pytest.fixture(scope="module", params=[(s, ms) for s in SIZES for ms in (10.0, 0.0)], ids=lambda p: f"{p[0]:g}-sp{p[1]:g}")
def problem_any_spacing(request):
    size, min_spacing = request.param
    return GridProblem(load_design(size), min_spacing=min_spacing)


def test_mask_matches_brute_force(problem_any_spacing):
    problem = problem_any_spacing
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(4):
        placed = {}
        for k in range(problem.num_macros):
            mask = problem.legal_mask(k, placed)
            if k in (1, 5, 9):  # check a few intermediate states exhaustively
                for a in range(problem.n * problem.n):
                    assert bool(mask[a]) == _brute_force_legal(problem, k, placed, a), (k, a)
                checked += 1
            legal = np.flatnonzero(mask)
            if legal.size == 0:
                break
            placed[k] = problem.anchor(int(rng.choice(legal)))
    assert checked > 0


def test_random_rollouts_are_legal(problem):
    rng = np.random.default_rng(2)
    successes = 0
    for _ in range(30):
        placed, ok = random_rollout(problem, rng)
        if ok:
            successes += 1
            rep = legality_report(problem.design, problem.to_placement(placed))
            assert rep["legal"] == 1.0, rep
    assert successes > 0


def _successful_rollout(problem, rng, max_tries=200):
    for _ in range(max_tries):
        placed, ok = random_rollout(problem, rng)
        if ok:
            return placed
    pytest.fail(f"no successful random rollout in {max_tries} tries")


def test_partial_cost_equals_original_fast_cost(problem):
    rng = np.random.default_rng(3)
    cf = CostFunction(fast_mode=True)
    for _ in range(10):
        placed = _successful_rollout(problem, rng)
        p = problem.to_placement(placed)
        original = cf.evaluate(problem.design, p)
        assert original.overlap == 0 and original.boundary == 0 and original.spacing == 0
        assert problem.partial_fast_cost(placed) == pytest.approx(original.total, rel=1e-9, abs=1e-9)


def test_rule_penalty_matches_original(problem):
    rng = np.random.default_rng(4)
    placed = _successful_rollout(problem, rng)
    p = problem.to_placement(placed)
    mine = 0.0
    for j, (x, y) in placed.items():
        mine += float(problem.rule_penalty_at(j, x + problem.widths[j] / 2, y + problem.heights[j] / 2))
    assert mine == pytest.approx(total_rule_penalty(problem.design, p), rel=1e-12)


def test_delta_map_telescopes(problem):
    rng = np.random.default_rng(5)
    for _ in range(5):
        placed = {}
        prev = 0.0
        total_delta = 0.0
        for k in range(problem.num_macros):
            mask = problem.legal_mask(k, placed)
            legal = np.flatnonzero(mask)
            if legal.size == 0:
                break
            a = int(rng.choice(legal))
            delta = problem.delta_cost_map(k, placed)[a]
            placed[k] = problem.anchor(a)
            now = problem.partial_fast_cost(placed)
            assert delta == pytest.approx(now - prev, rel=1e-9, abs=1e-9)
            total_delta += delta
            prev = now
        assert total_delta == pytest.approx(prev, rel=1e-9, abs=1e-9)


def test_footprint_covers_macro(problem):
    k = 0
    x, y = problem.anchor(problem.n * 2 + 3)
    fp = problem.footprint(k, x, y)
    rows, cols = np.nonzero(fp)
    assert rows.min() == 2 and cols.min() == 3
    # covered cells span the macro's extent
    assert (cols.max() + 1) * problem.cell_w >= x + problem.widths[k] - 1e-9
    assert cols.max() * problem.cell_w < x + problem.widths[k]
    assert (rows.max() + 1) * problem.cell_h >= y + problem.heights[k] - 1e-9
    assert rows.max() * problem.cell_h < y + problem.heights[k]

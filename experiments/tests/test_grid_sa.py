"""Tests for macro_rl.grid_sa and run_grid_sa.py (SA on the RL grid)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_grid_sa  # noqa: E402
import run_search  # noqa: E402
from macro_rl import grid_sa  # noqa: E402
from macro_rl.core import GridProblem, evaluate, legality_report, load_design, random_rollout  # noqa: E402


@pytest.fixture(scope="module")
def problem():
    return GridProblem(load_design(1000.0))


def _random_cells(problem, seed):
    placed, ok = random_rollout(problem, np.random.default_rng(seed))
    assert ok
    return grid_sa.cells_from_placement(problem, problem.to_placement(placed))


def test_cells_round_trip_and_off_grid_is_rejected(problem):
    cells = _random_cells(problem, 0)
    placement = problem.to_placement(grid_sa.anchors(problem, cells))
    assert grid_sa.cells_from_placement(problem, placement) == cells
    name = problem.order[0]
    x, y = placement.get_pos(name)
    placement.set_pos(name, x + 7.0, y)
    with pytest.raises(ValueError, match="grid anchor"):
        grid_sa.cells_from_placement(problem, placement)


def test_max_cells_is_the_last_cell_inside_the_chip(problem):
    max_r, max_c = grid_sa.max_cells(problem)
    for k in range(problem.num_macros):
        assert problem.xs[max_c[k]] + problem.widths[k] <= problem.W + 1e-9
        assert problem.ys[max_r[k]] + problem.heights[k] <= problem.H + 1e-9
        if max_c[k] + 1 < problem.n:
            assert problem.xs[max_c[k] + 1] + problem.widths[k] > problem.W
        if max_r[k] + 1 < problem.n:
            assert problem.ys[max_r[k] + 1] + problem.heights[k] > problem.H


def test_cost_and_legality_match_pf22(problem):
    """grid_cost == PF22 fast cost, and is_legal == legality_report, on legal and illegal placements."""
    rng = np.random.default_rng(1)
    seen = set()
    for seed in range(5):
        cells = _random_cells(problem, seed)
        placement = problem.to_placement(grid_sa.anchors(problem, cells))
        assert grid_sa.is_legal(problem, cells)
        assert grid_sa.grid_cost(problem, cells) == pytest.approx(evaluate(problem.design, placement)["fast_total"])
        for _ in range(20):  # random swaps / nudges: some legal, some not
            cand = dict(cells)
            k = int(rng.integers(problem.num_macros))
            r, c = cand[k]
            cand[k] = (min(max(r + int(rng.integers(-2, 3)), 0), problem.n - 1),
                       min(max(c + int(rng.integers(-2, 3)), 0), problem.n - 1))
            p = problem.to_placement(grid_sa.anchors(problem, cand))
            legal = legality_report(problem.design, p, min_spacing=problem.min_spacing)["legal"] == 1.0
            assert grid_sa.is_legal(problem, cand) == legal
            seen.add(legal)
    assert seen == {True, False}


def test_sa_keeps_the_best_legal_placement_and_is_seeded(problem):
    start = _random_cells(problem, 2)
    start_cost = grid_sa.grid_cost(problem, start)
    best, hist, extra = grid_sa.grid_simulated_annealing(problem, start, iterations=1200, seed=0, history_every=500)
    assert grid_sa.is_legal(problem, best)
    assert hist[0] == pytest.approx(start_cost)
    assert len(hist) == 1 + 3  # start, 500, 1000, 1200
    assert hist == sorted(hist, reverse=True)
    assert hist[-1] == pytest.approx(grid_sa.grid_cost(problem, best)) and hist[-1] < start_cost
    assert 0 < extra["accepted_moves"] <= 1200 and extra["rejected_illegal"] > 0
    again, hist2, _ = grid_sa.grid_simulated_annealing(problem, start, iterations=1200, seed=0, history_every=500)
    assert again == best and hist2 == hist


def test_swaps_only_stay_legal_and_inside_the_chip(problem):
    """swap_probability = 1: every candidate is a swap (sizes differ, so the clamp is exercised)."""
    start = _random_cells(problem, 3)
    best, hist, extra = grid_sa.grid_simulated_annealing(problem, start, iterations=300, swap_probability=1.0,
                                                         seed=1, history_every=100)
    assert grid_sa.is_legal(problem, best)
    max_r, max_c = grid_sa.max_cells(problem)
    assert all(0 <= r <= max_r[k] and 0 <= c <= max_c[k] for k, (r, c) in best.items())
    assert best != start and hist[-1] < hist[0]  # some swaps were accepted and helped
    assert extra["accepted_moves"] > 0 and extra["rejected_illegal"] > 0


def test_sa_on_the_450_chip():
    small = GridProblem(load_design(450.0))
    placed, ok = None, False
    for seed in range(20):  # random placement fails often on the dense chip
        placed, ok = random_rollout(small, np.random.default_rng(seed))
        if ok:
            break
    assert ok
    start = grid_sa.cells_from_placement(small, small.to_placement(placed))
    best, hist, _ = grid_sa.grid_simulated_annealing(small, start, iterations=600, max_displacement=36.0,
                                                     min_displacement=2.25, seed=0, history_every=300)
    final = small.to_placement(grid_sa.anchors(small, best))
    assert legality_report(small.design, final, min_spacing=small.min_spacing)["legal"] == 1.0
    assert hist[-1] == pytest.approx(evaluate(small.design, final)["fast_total"]) and hist[-1] <= hist[0]


def test_illegal_start_is_rejected(problem):
    with pytest.raises(ValueError, match="legality"):
        grid_sa.grid_simulated_annealing(problem, {k: (0, 0) for k in range(problem.num_macros)}, iterations=10)
    with pytest.raises(ValueError, match="every macro"):
        grid_sa.grid_simulated_annealing(problem, {0: (0, 0)}, iterations=10)


def test_run_grid_sa_end_to_end(tmp_path):
    search_dir = tmp_path / "search"
    assert run_search.main(["--baseline", "--budgets", "1", "4", "--eval-seeds", "1000",
                            "--out", str(search_dir / "baseline_c1000")]) == 0
    out = tmp_path / "grid"
    assert run_grid_sa.main(["--budget", "4", "--budgets", "120", "--seeds", "0", "1", "--search-dir",
                             str(search_dir), "--allow-missing", "--out", str(out)]) == 0
    data = json.loads((out / "grid_sa.json").read_text())
    groups = [r["group"] for r in data["runs"]]
    assert list(dict.fromkeys(groups)) == ["S1_grid_greedy", "S4_random", "S5_cost_beam"]  # RL runs missing
    s1 = next(r for r in data["runs"] if r["group"] == "S1_grid_greedy")
    beam1 = json.loads((search_dir / "baseline_c1000" / "search.json").read_text())["methods"]["cost_beam"]["1"]
    assert s1["label"] == "grid_greedy" and s1["start_fast"] == pytest.approx(beam1["fast_cost"])
    for r in data["runs"]:
        assert r["final_legal"] == 1.0 and r["final_fast"] <= r["start_fast"] + 1e-9
        assert r["history_evals"] == [0, 120] and len(r["history"]) == 2
    assert data["summary"]["S1_grid_greedy"]["120"]["runs"] == 2
    assert (out / "grid_sa_runs.csv").is_file()


def test_run_grid_sa_without_starts_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no starts"):
        run_grid_sa.main(["--budgets", "120", "--search-dir", str(tmp_path), "--allow-missing",
                          "--out", str(tmp_path / "o")])

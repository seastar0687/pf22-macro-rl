"""Tests for beam search and the best-of-K controls (research plan, sections 6 and 13)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macro_rl.core import GridProblem, legality_report, load_design  # noqa: E402
from macro_rl.env import EnvConfig, MacroPlacementCore  # noqa: E402
from macro_rl.evaluate import run_episodes  # noqa: E402
from macro_rl.search import beam_search, best_of_k_curve, uniform_score_fn  # noqa: E402

CONFIG = EnvConfig(reward_mode="dense", reward_mu=336.33, reward_sigma=88.84, wire_channel=True)


@pytest.fixture(scope="module")
def problem():
    return GridProblem(load_design(CONFIG.chip_size))


def state_dependent_scores(seed=0):
    """A fixed random linear 'network': scores depend on the whole observation."""
    rng = np.random.default_rng(seed)
    w_grid = rng.normal(size=(15 * 400, 400)).astype(np.float32) * 0.05
    w_vec = rng.normal(size=(15, 400)).astype(np.float32)

    def score_fn(grid, vec):
        return grid.reshape(len(grid), -1) @ w_grid + vec @ w_vec

    return score_fn


def _check_record(problem, rec):
    assert rec["success"]
    placed = {k: problem.anchor(a) for k, a in enumerate(rec["actions"])}
    assert legality_report(problem.design, problem.to_placement(placed))["legal"] == 1.0
    assert problem.partial_fast_cost(placed) == pytest.approx(rec["fast_cost"])


def test_q_beam_width_1_equals_deterministic_placement(problem):
    score_fn = state_dependent_scores()
    beam = beam_search(CONFIG, problem, 1, "q", score_fn)
    det = run_episodes(CONFIG, problem, score_fn, 1, "greedy")[0]
    assert beam["actions"] == det["actions"]
    assert beam["completed"] == 1 and beam["network_calls"] == problem.num_macros
    _check_record(problem, beam)


def test_logp_beam_width_1_equals_deterministic_placement(problem):
    score_fn = state_dependent_scores(1)
    beam = beam_search(CONFIG, problem, 1, "logp", score_fn)
    det = run_episodes(CONFIG, problem, score_fn, 1, "greedy")[0]
    assert beam["actions"] == det["actions"]


def test_cost_beam_width_1_equals_grid_greedy(problem):
    """Grid Greedy: each macro on the legal cell with the smallest fast-cost increase."""
    env = MacroPlacementCore(CONFIG, problem=problem)
    env.reset()
    actions = []
    while not env.done:
        delta = np.where(env.action_masks(), env.current_delta, np.inf)
        a = int(np.argmin(delta))  # ties -> lowest index
        actions.append(a)
        _, _, _, _, info = env.step(a)
    beam = beam_search(CONFIG, problem, 1, "cost")
    assert beam["actions"] == actions
    assert beam["fast_cost"] == pytest.approx(info["fast_cost"])
    _check_record(problem, beam)


def test_wider_beam_keeps_top_candidates_and_is_legal(problem):
    rec = beam_search(CONFIG, problem, 16, "cost")
    _check_record(problem, rec)
    assert 1 <= rec["completed"] <= 16
    # (a wider beam is NOT guaranteed to beat B = 1, so no cost comparison here)


def test_beam_keeps_exactly_the_top_b_candidates(problem):
    """Step 0 has one beam and G = 0, so the kept cells are the top-B legal cells by score."""
    table = np.random.default_rng(3).normal(size=problem.n * problem.n)
    table[:40] = table.max()  # ties at the top -> broken by the smaller action index
    trace = []
    beam_search(CONFIG, problem, 5, "q", lambda g, v: np.tile(table, (len(g), 1)), trace=trace)
    env = MacroPlacementCore(CONFIG, problem=problem)
    env.reset()
    legal = np.flatnonzero(env.action_masks())
    expected = sorted(legal, key=lambda a: (-table[a], a))[:5]
    assert [b[0] for b in trace[0]] == [int(a) for a in expected]


def test_dead_end_children_are_replaced():
    """450 chip: children whose next macro has no room are replaced by the next-best candidates."""
    cfg = EnvConfig(chip_size=450.0, reward_mode="dense", reward_mu=342.54, reward_sigma=74.20)
    p450 = GridProblem(load_design(450.0))
    table = np.random.default_rng(2).normal(size=400)
    trace = []
    rec = beam_search(cfg, p450, 8, "q", lambda g, v: np.tile(table, (len(g), 1)), trace=trace)
    assert rec["dead_ends"] > 0  # this seed hits dead ends ...
    assert [len(t) for t in trace[:-1]] == [8] * (p450.num_macros - 1)  # ... yet every step keeps 8 beams
    assert rec["completed"] == 8
    _check_record(p450, rec)


def test_clone_is_independent(problem):
    env = MacroPlacementCore(CONFIG, problem=problem)
    env.reset()
    a = int(np.flatnonzero(env.action_masks())[0])
    twin = env.clone()
    twin.step(a)
    assert env.episode_return == 0.0 and not env.placed and twin.placed
    assert env.action_masks().sum() > 0 and env.observation()["vec"][0] == 1.0


def test_best_of_k_is_monotone_and_prefix_consistent(problem):
    budgets = [1, 4, 16]
    curve = best_of_k_curve(CONFIG, problem, uniform_score_fn(400), budgets, 1.0, np.random.default_rng(0))
    costs = [curve[k]["fast_cost"] for k in budgets]
    assert costs[0] >= costs[1] >= costs[2]
    # the K = 1 entry is the first sampled placement under the same rng
    first = run_episodes(CONFIG, problem, uniform_score_fn(400), 16, "sample", 1.0, np.random.default_rng(0))[0]
    assert curve[1]["actions"] == first["actions"]
    for k in budgets:
        _check_record(problem, curve[k])


def test_bad_arguments(problem):
    with pytest.raises(ValueError):
        beam_search(CONFIG, problem, 0, "cost")
    with pytest.raises(ValueError):
        beam_search(CONFIG, problem, 4, "q")  # needs a score_fn
    with pytest.raises(ValueError):
        beam_search(CONFIG, problem, 4, "nope")

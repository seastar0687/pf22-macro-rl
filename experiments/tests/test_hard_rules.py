"""Tests for the hard 10 um rule used with PF22's Greedy and SA."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macro_rl.core import Placement, evaluate, legality_report, load_design  # noqa: E402
from macro_rl.hard_rules import HardSpacingCost, hard_zone_greedy_placement, is_legal  # noqa: E402

from algorithms import greedy, simulated_annealing  # noqa: E402  (PF22)


def test_hard_greedy_is_legal():
    design = load_design(1000.0)
    p = hard_zone_greedy_placement(design)
    rep = legality_report(design, p)
    assert rep["legal"] == 1.0 and rep["min_pair_distance"] >= 10.0 - 1e-6


def test_hard_greedy_fails_on_the_450_chip():
    """With the zone centre fixed upstream (PF22 8ff35f4), Greedy fills the dense 450 um chip
    so that Memory_controller has no legal candidate on PF22's grid; PF22's own Greedy breaks the rule there."""
    with pytest.raises(RuntimeError, match="no legal candidate for macro Memory_controller"):
        hard_zone_greedy_placement(load_design(450.0))
    design = load_design(450.0)
    assert legality_report(design, greedy.zone_greedy_placement(design))["legal"] == 0.0


@pytest.mark.parametrize("chip", [1000.0])
def test_hard_greedy_matches_pf22_while_pf22_is_legal(chip):
    """Until PF22 first picks a spot that breaks the rule, both pick the same positions
    (a zero-penalty PF22 choice is the minimum zone distance over legal candidates)."""
    design = load_design(chip)
    ours = hard_zone_greedy_placement(design).positions
    pf22 = greedy.zone_greedy_placement(load_design(chip)).positions
    order = sorted(design.macro_names(), key=lambda n: greedy.macro_priority(design, n), reverse=True)
    checked = 0
    for k, name in enumerate(order):
        prefix = Placement(positions={n: pf22[n] for n in order[: k + 1]})
        if legality_report(design, prefix)["spacing_violations"] > 0:
            break
        assert ours[name] == pf22[name]
        checked += 1
    assert 1 <= checked < len(order)  # PF22 does break the rule at some point


def test_hard_cost_is_inf_when_illegal():
    design = load_design(1000.0)
    p = hard_zone_greedy_placement(design)
    cf = HardSpacingCost()
    assert cf(design, p) == pytest.approx(evaluate(design, p)["fast_total"])
    a, b = design.macro_names()[:2]
    bad = p.copy()
    bad.set_pos(a, *bad.get_pos(b))  # overlap
    assert not is_legal(design, bad)
    assert cf(design, bad) == math.inf and cf.rejected == 1


def test_hard_sa_stays_legal():
    design = load_design(1000.0)
    start = hard_zone_greedy_placement(design)
    cf = HardSpacingCost()
    res = simulated_annealing.optimize(design, initial_placement=start.copy(), cost_function=cf,
                                       config={"iterations": 2000, "seed": 0, "history_every": 500})
    assert is_legal(design, res["placement"])
    assert cf.rejected > 0  # PF22's moves do propose illegal placements
    assert all(math.isfinite(h) for h in res["history"])
    assert res["cost"] <= evaluate(design, start)["fast_total"] + 1e-9

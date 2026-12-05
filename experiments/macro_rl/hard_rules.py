"""Hard 10 um spacing for PF22's Greedy and SA (the rule the RL action mask enforces).

PF22 treats spacing as a soft penalty: ``zone_greedy_placement`` weighs it by 3 and
SA's fast cost adds ``w_spacing * spacing_cost``, so both may end slightly below
10 um (e.g. 8.3 um for the 1000 um Greedy). Here the rule is hard, without editing PF22:

- ``hard_zone_greedy_placement``: PF22's zone Greedy (same order, candidate grid and
  zone-distance score), but candidates that break the rule are skipped.
- ``HardSpacingCost``: PF22's fast cost, but +inf for any placement that is not legal
  under ``core.legality_report``. Passed to PF22's unmodified
  ``simulated_annealing.optimize``, every illegal move is rejected
  (exp(-inf / T) = 0), so a legal start stays legal.

Legal = every macro inside the chip, no overlap, and every pair >= min_spacing apart
(rectangle distance, the definition of PF22's own ``spacing_cost``).
"""

from __future__ import annotations

import math

from .core import CostFunction, Design, Placement, legality_report

from algorithms.greedy import grid_candidate_positions, macro_priority, preferred_zone_center  # noqa: E402  (PF22)
from model.rules import apply_default_macro_metadata  # noqa: E402  (PF22)

LEGAL_TOL = 1e-6  # same tolerance as core.legality_report


def is_legal(design: Design, placement: Placement, min_spacing: float = 10.0) -> bool:
    return legality_report(design, placement, min_spacing=min_spacing)["legal"] == 1.0


def _rect_distance(a, b) -> float:
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return math.hypot(dx, dy)


def hard_zone_greedy_placement(design: Design, min_spacing: float = 10.0) -> Placement:
    """PF22 ``zone_greedy_placement`` restricted to legal candidates.

    With no rule violations PF22's score is just the zone distance, so wherever the
    original picks a legal position this picks the same one. Raises RuntimeError if a
    macro has no legal candidate on PF22's grid.
    """
    apply_default_macro_metadata(design)
    placement = Placement()
    candidates = grid_candidate_positions(design)
    ordered = sorted(design.macro_names(), key=lambda n: macro_priority(design, n), reverse=True)

    for name in ordered:
        macro = design.macros[name]
        zcx, zcy = preferred_zone_center(design, name)
        if macro.width > design.chip_width + LEGAL_TOL or macro.height > design.chip_height + LEGAL_TOL:
            raise RuntimeError(f"hard Greedy: macro {name} is larger than the chip")
        placed_boxes = [placement.bbox(design, o) for o in placement.positions]
        best_pos, best_score = None, math.inf
        for cx, cy in candidates:
            x = min(max(0.0, cx - macro.width * 0.5), max(0.0, design.chip_width - macro.width))
            y = min(max(0.0, cy - macro.height * 0.5), max(0.0, design.chip_height - macro.height))
            box = (x, y, x + macro.width, y + macro.height)
            if any(_rect_distance(box, b) < min_spacing - LEGAL_TOL for b in placed_boxes):
                continue
            score = abs(x + macro.width * 0.5 - zcx) + abs(y + macro.height * 0.5 - zcy)
            if score < best_score:  # strict: first candidate wins ties, as in PF22
                best_pos, best_score = (x, y), score
        if best_pos is None:
            raise RuntimeError(f"hard Greedy: no legal candidate for macro {name}")
        placement.set_pos(name, *best_pos)
    return placement


class HardSpacingCost(CostFunction):
    """PF22 fast cost; +inf if the placement breaks the hard rules.

    ``evaluate`` (used by PF22 for the final breakdown) is unchanged. ``rejected``
    counts the illegal placements seen.
    """

    def __init__(self, min_spacing: float = 10.0) -> None:
        super().__init__(fast_mode=True)
        self.min_spacing = min_spacing
        self.rejected = 0

    def __call__(self, design: Design, placement: Placement) -> float:
        if not is_legal(design, placement, self.min_spacing):
            self.rejected += 1
            return math.inf
        return super().__call__(design, placement)

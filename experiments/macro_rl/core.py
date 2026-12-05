"""Shared grid-placement core for the baseline check and the RL environment.

The original PF22 code (git submodule third_party/PF22_GNN_CPU) is imported
read-only; nothing here modifies it.

Conventions
-----------
- The chip is split into an ``n x n`` grid (default 20 x 20).
- An action is a cell index ``a = row * n + col``. The macro's lower-left
  corner goes to ``(col * cell_w, row * cell_h)``. Row 0 is the bottom (y = 0).
- A cell is legal for the current macro when the macro stays inside the chip
  and its rectangle distance to every placed macro is >= ``min_spacing``
  (the same distance definition as the original ``spacing_cost``).
- "Fast cost" is the original ``total_cost(..., fast_mode=True)``. With a
  legal placement the overlap/boundary/spacing terms are zero, so it reduces
  to ``w_hpwl * hpwl + w_timing * timing + w_zone * rule_penalty``.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Original PF22 pipeline, pinned as a git submodule (SpeedTomy/PF22_GNN_CPU @ 8ff35f4).
# Override with the PF22_DIR environment variable to point at another checkout.
PF22_DIR = Path(
    os.environ.get("PF22_DIR")
    or PROJECT_ROOT / "third_party" / "PF22_GNN_CPU" / "code_python_macro" / "macro_placement_project"
).resolve()
if not (PF22_DIR / "main.py").is_file():
    raise ImportError(
        f"PF22 code not found at {PF22_DIR}. Run `git submodule update --init` "
        "or set the PF22_DIR environment variable."
    )
if str(PF22_DIR) not in sys.path:
    sys.path.insert(0, str(PF22_DIR))

from main import load_design_from_csv  # noqa: E402  (original loader)
from model.costs import CostFunction  # noqa: E402
from model.design import Design, Placement  # noqa: E402
from model.rules import (  # noqa: E402
    DEFAULT_COST_WEIGHTS,
    DEFAULT_PHYSICAL_RULES,
    preferred_zone_for_macro,
)

SPACING_EPS = 1e-9


def load_design(chip_size: float = 1000.0) -> Design:
    """Load the 13-macro CPU design on a square chip of the given side (um)."""
    return load_design_from_csv(PF22_DIR / "data", chip_width=chip_size, chip_height=chip_size)


def area_order(design: Design) -> List[str]:
    """Fixed placement order: largest area first, name as tie-breaker."""
    return sorted(design.macro_names(), key=lambda n: (-design.macros[n].area, n))


@dataclass
class Net2:
    """A two-pin net between macro indices ``a`` and ``b``."""

    a: int
    b: int
    weight: float
    criticality: float


@dataclass
class GridProblem:
    """Pre-computed geometry and cost data for one design + grid."""

    design: Design
    n: int = 20
    min_spacing: float = float(DEFAULT_PHYSICAL_RULES["min_spacing_um"])
    order: List[str] = field(default_factory=list)
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_COST_WEIGHTS))

    def __post_init__(self) -> None:
        d = self.design
        if not self.order:
            self.order = area_order(d)
        if sorted(self.order) != sorted(d.macro_names()):
            raise ValueError("order must be a permutation of the design's macros")
        self.num_macros = len(self.order)
        self.index = {name: i for i, name in enumerate(self.order)}
        self.W = float(d.chip_width)
        self.H = float(d.chip_height)
        self.cell_w = self.W / self.n
        self.cell_h = self.H / self.n
        self.xs = np.arange(self.n) * self.cell_w  # anchor x per column
        self.ys = np.arange(self.n) * self.cell_h  # anchor y per row
        self.widths = np.array([d.macros[m].width for m in self.order], dtype=float)
        self.heights = np.array([d.macros[m].height for m in self.order], dtype=float)
        self.types = [d.macros[m].macro_type for m in self.order]

        # Cost normalisers, copied from the original cost functions.
        self.wl_norm = max(1.0, self.W + self.H)  # hpwl / timing
        self.diag = math.hypot(self.W, self.H)  # preferred zone
        self.edge_margin = 0.20 * min(self.W, self.H)  # edge-macro penalty

        self.zones: List[Optional[Tuple[float, float, float, float]]] = [
            preferred_zone_for_macro(d, d.macros[m]) for m in self.order
        ]

        # The incremental cost below assumes 2-pin nets (true for this dataset).
        self.nets: List[Net2] = []
        for net in d.nets:
            ms = net.unique_macros()
            if len(ms) != 2:
                raise ValueError(f"net {net.name} has {len(ms)} macros; only 2-pin nets are supported")
            self.nets.append(Net2(self.index[ms[0]], self.index[ms[1]], float(net.weight), float(net.criticality)))
        self.nets_of: List[List[Net2]] = [[] for _ in range(self.num_macros)]
        for net in self.nets:
            self.nets_of[net.a].append(net)
            self.nets_of[net.b].append(net)

    # ------------------------------------------------------------------ geometry
    def anchor(self, action: int) -> Tuple[float, float]:
        row, col = divmod(int(action), self.n)
        return float(self.xs[col]), float(self.ys[row])

    def legal_mask(self, k: int, placed: Dict[int, Tuple[float, float]]) -> np.ndarray:
        """Boolean (n*n,) mask of legal anchors for macro ``k`` given ``placed``.

        ``placed`` maps macro index -> lower-left (x, y).
        """
        w, h = self.widths[k], self.heights[k]
        ok_x = self.xs + w <= self.W + SPACING_EPS
        ok_y = self.ys + h <= self.H + SPACING_EPS
        legal = ok_y[:, None] & ok_x[None, :]
        for j, (bx, by) in placed.items():
            bx2, by2 = bx + self.widths[j], by + self.heights[j]
            dx = np.maximum(np.maximum(bx - (self.xs + w), self.xs - bx2), 0.0)
            dy = np.maximum(np.maximum(by - (self.ys + h), self.ys - by2), 0.0)
            dist = np.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)
            legal &= dist >= self.min_spacing - SPACING_EPS
            # Overlapping rectangles also have dist == 0, so with min_spacing == 0
            # the check above would accept them; forbid positive-area overlap
            # explicitly (touching edges stay legal).
            over_x = (self.xs < bx2 - SPACING_EPS) & (self.xs + w > bx + SPACING_EPS)
            over_y = (self.ys < by2 - SPACING_EPS) & (self.ys + h > by + SPACING_EPS)
            legal &= ~(over_y[:, None] & over_x[None, :])
        return legal.reshape(-1)

    def footprint(self, k: int, x: float, y: float) -> np.ndarray:
        """(n, n) 0/1 map of grid cells overlapped (positive area) by macro k."""
        grid = np.zeros((self.n, self.n), dtype=np.float32)
        c0 = int(math.floor(x / self.cell_w + 1e-9))
        r0 = int(math.floor(y / self.cell_h + 1e-9))
        c1 = int(math.ceil((x + self.widths[k]) / self.cell_w - 1e-9)) - 1
        r1 = int(math.ceil((y + self.heights[k]) / self.cell_h - 1e-9)) - 1
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, self.n - 1), min(r1, self.n - 1)
        grid[r0 : r1 + 1, c0 : c1 + 1] = 1.0
        return grid

    # ------------------------------------------------------------------ costs
    def rule_penalty_at(self, k: int, cx, cy):
        """Preferred-zone + edge penalty of macro k with centre (cx, cy).

        Vectorised over numpy arrays; mirrors model.rules.preferred_zone_penalty
        and model.rules.edge_macro_penalty for a single macro.
        """
        cx = np.asarray(cx, dtype=float)
        cy = np.asarray(cy, dtype=float)
        pen = np.zeros(np.broadcast(cx, cy).shape, dtype=float)
        zone = self.zones[k]
        if zone is not None and self.diag > 0:
            x1, y1, x2, y2 = zone
            dx = np.maximum(np.maximum(x1 - cx, 0.0), cx - x2)
            dy = np.maximum(np.maximum(y1 - cy, 0.0), cy - y2)
            pen = pen + (np.hypot(dx, dy) / self.diag) ** 2
        if self.types[k] in {"io", "clock", "power", "memory_controller"} and self.edge_margin > 0:
            dist_edge = np.minimum(np.minimum(cx, cy), np.minimum(self.W - cx, self.H - cy))
            over = np.maximum(dist_edge - self.edge_margin, 0.0)
            pen = pen + (over / self.edge_margin) ** 2
        return pen

    def delta_cost_map(self, k: int, placed: Dict[int, Tuple[float, float]]) -> np.ndarray:
        """Fast-cost increase for every anchor if macro k is placed there.

        Returns an (n*n,) array. Only nets to already-placed macros count, so the
        sum of the chosen deltas over an episode equals the full fast cost of the
        finished (legal) placement.
        """
        w, h = self.widths[k], self.heights[k]
        cx = (self.xs + w / 2.0)[None, :]  # (1, n)
        cy = (self.ys + h / 2.0)[:, None]  # (n, 1)
        hpwl = np.zeros((self.n, self.n))
        timing = np.zeros((self.n, self.n))
        for net in self.nets_of[k]:
            other = net.b if net.a == k else net.a
            if other not in placed:
                continue
            ox, oy = placed[other]
            ocx, ocy = ox + self.widths[other] / 2.0, oy + self.heights[other] / 2.0
            d = (np.abs(cx - ocx) + np.abs(cy - ocy)) / self.wl_norm
            hpwl += net.weight * d  # 2-pin HPWL == Manhattan distance of centres
            timing += net.criticality * net.weight * d * d
        rule = self.rule_penalty_at(k, cx, cy)
        total = (
            self.weights["hpwl"] * hpwl
            + self.weights["timing"] * timing
            + self.weights["preferred_zone"] * rule
        )
        return total.reshape(-1)

    def partial_fast_cost(self, placed: Dict[int, Tuple[float, float]]) -> float:
        """Fast cost of a partial placement (only nets with both ends placed)."""
        centres = {
            j: (x + self.widths[j] / 2.0, y + self.heights[j] / 2.0) for j, (x, y) in placed.items()
        }
        hpwl = timing = rule = 0.0
        for net in self.nets:
            if net.a in centres and net.b in centres:
                (ax, ay), (bx, by) = centres[net.a], centres[net.b]
                d = (abs(ax - bx) + abs(ay - by)) / self.wl_norm
                hpwl += net.weight * d
                timing += net.criticality * net.weight * d * d
        for j, (cx, cy) in centres.items():
            rule += float(self.rule_penalty_at(j, cx, cy))
        return (
            self.weights["hpwl"] * hpwl
            + self.weights["timing"] * timing
            + self.weights["preferred_zone"] * rule
        )

    def to_placement(self, placed: Dict[int, Tuple[float, float]]) -> Placement:
        p = Placement()
        for j, (x, y) in placed.items():
            p.set_pos(self.order[j], x, y)
        return p


# ---------------------------------------------------------------------- checks


def legality_report(design: Design, placement: Placement, min_spacing: float = 10.0) -> Dict[str, float]:
    """Hard-constraint check of a complete placement (any coordinates)."""
    names = design.macro_names()
    missing = placement.missing_macros(design)
    overlap_area = 0.0
    boundary = 0.0
    spacing_violations = 0
    min_dist = float("inf")
    for name in names:
        if name in missing:
            continue
        x1, y1, x2, y2 = placement.bbox(design, name)
        boundary += max(0.0, -x1) + max(0.0, -y1)
        boundary += max(0.0, x2 - design.chip_width) + max(0.0, y2 - design.chip_height)
    placed = [n for n in names if n not in missing]
    for i in range(len(placed)):
        ax1, ay1, ax2, ay2 = placement.bbox(design, placed[i])
        for j in range(i + 1, len(placed)):
            bx1, by1, bx2, by2 = placement.bbox(design, placed[j])
            iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            ih = max(0.0, min(ay2, by2) - max(ay1, by1))
            overlap_area += iw * ih
            dx = max(bx1 - ax2, ax1 - bx2, 0.0)
            dy = max(by1 - ay2, ay1 - by2, 0.0)
            dist = math.hypot(dx, dy)
            min_dist = min(min_dist, dist)
            if dist < min_spacing - 1e-6:
                spacing_violations += 1
    # "no_overlap": no overlap and inside the chip (what PF22 calls legal).
    # "legal": additionally every pair is >= min_spacing apart (what the RL mask enforces).
    no_overlap = not missing and overlap_area <= 1e-9 and boundary <= 1e-9
    legal = no_overlap and spacing_violations == 0
    return {
        "legal": float(legal),
        "no_overlap": float(no_overlap),
        "missing": float(len(missing)),
        "overlap_area": overlap_area,
        "boundary_excess": boundary,
        "spacing_violations": float(spacing_violations),
        "min_pair_distance": min_dist if math.isfinite(min_dist) else None,
    }


def evaluate(design: Design, placement: Placement) -> Dict[str, float]:
    """Original fast + full cost breakdown, flattened with prefixes."""
    fast = CostFunction(fast_mode=True).evaluate(design, placement).as_dict()
    full = CostFunction(fast_mode=False).evaluate(design, placement).as_dict()
    w = DEFAULT_COST_WEIGHTS
    out = {"fast_total": fast["total"], "full_total": full["total"]}
    for key in ("hpwl", "timing", "preferred_zone", "congestion", "thermal", "overlap", "boundary", "spacing"):
        out[f"raw_{key}"] = full[key]
        out[f"weighted_{key}"] = w[key] * full[key]
    return out


# ---------------------------------------------------------------------- rollouts


def random_rollout(problem: GridProblem, rng: np.random.Generator):
    """Place macros in order, each on a uniformly random legal cell.

    Returns ``(placed, success)``. On failure ``placed`` is partial.
    """
    placed: Dict[int, Tuple[float, float]] = {}
    for k in range(problem.num_macros):
        mask = problem.legal_mask(k, placed)
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            return placed, False
        placed[k] = problem.anchor(int(rng.choice(legal)))
    return placed, True

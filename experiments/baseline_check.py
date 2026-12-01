"""Baseline check: Greedy, random grid placement and SA on two chip sizes.

Records legality, fast/full cost and the weighted contribution of every cost
term, plus the random-placement statistics used to normalise the RL reward.

Usage (from the project root):
    python3 experiments/baseline_check.py
    python3 experiments/baseline_check.py --random-samples 200 --sa-iterations 3000   # quick run
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from macro_rl.core import (  # noqa: E402
    PF22_DIR,
    PROJECT_ROOT,
    GridProblem,
    evaluate,
    legality_report,
    load_design,
    random_rollout,
)
from algorithms import greedy, simulated_annealing  # noqa: E402  (PF22, on sys.path via core)
from model.costs import CostFunction  # noqa: E402

TERMS = ("hpwl", "timing", "preferred_zone", "congestion", "thermal")
HARD_TERMS = ("overlap", "boundary", "spacing")


def time_eval(design, placement, fast: bool, n: int = 300) -> float:
    cf = CostFunction(fast_mode=fast)
    t0 = time.perf_counter()
    for _ in range(n):
        cf.evaluate(design, placement)
    return (time.perf_counter() - t0) / n * 1000.0


def row_for(size: float, method: str, variant: str, seed, design, placement, runtime_s: float) -> Dict:
    # For random_grid rows `seed` is the sample index i (generator default_rng([random_seed, i])).
    row = {"chip": size, "method": method, "variant": variant, "seed": seed, "runtime_s": runtime_s}
    row.update(legality_report(design, placement))
    row.update(evaluate(design, placement))
    return row


def describe(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def share(row: Dict) -> Dict[str, float]:
    """Fraction of the full cost contributed by each weighted term."""
    total = row["full_total"]
    out = {t: (row[f"weighted_{t}"] / total if total > 0 else 0.0) for t in TERMS}
    hard = sum(row[f"weighted_{t}"] for t in HARD_TERMS)
    out["hard_penalties"] = hard / total if total > 0 else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip-sizes", type=float, nargs="+", default=[1000.0, 450.0])
    ap.add_argument("--grid", type=int, default=20)
    ap.add_argument("--random-samples", type=int, default=1000)
    ap.add_argument("--random-seed", type=int, default=0)
    ap.add_argument("--sa-iterations", type=int, default=30000, help="PF22 benchmark budget was 30k steps")
    ap.add_argument("--sa-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "baseline_check")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    def _portable(v):
        # Store paths relative to the project root so results carry no local paths.
        if not isinstance(v, Path):
            return v
        try:
            return v.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return v.name

    summary: Dict = {
        "args": {k: _portable(v) for k, v in vars(args).items()},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pf22_dir": _portable(PF22_DIR),
        },
        "chips": {},
    }

    for size in args.chip_sizes:
        print(f"\n===== chip {size:g} x {size:g} =====", flush=True)
        design = load_design(size)
        problem = GridProblem(design, n=args.grid)
        chip_sum: Dict = {
            "utilization": design.utilization,
            "cell_um": problem.cell_w,
        }

        # --- Greedy (deterministic)
        t0 = time.perf_counter()
        g_place = greedy.zone_greedy_placement(design, spacing_um=10.0)
        g_row = row_for(size, "greedy", "zone", "", design, g_place, time.perf_counter() - t0)
        rows.append(g_row)
        chip_sum["greedy"] = {
            k: g_row[k] for k in ("legal", "no_overlap", "spacing_violations", "min_pair_distance", "fast_total", "full_total")
        }
        chip_sum["greedy"]["full_share"] = share(g_row)
        chip_sum["eval_ms"] = {
            "fast": time_eval(design, g_place, True),
            "full": time_eval(design, g_place, False),
        }
        print(
            f"greedy: no_overlap={g_row['no_overlap']:.0f} spacing_ok={g_row['legal']:.0f} "
            f"(min dist {g_row['min_pair_distance']:.1f}) fast={g_row['fast_total']:.2f} full={g_row['full_total']:.2f}",
            flush=True,
        )
        print(f"eval time: fast {chip_sum['eval_ms']['fast']:.3f} ms, full {chip_sum['eval_ms']['full']:.3f} ms", flush=True)

        # --- Random grid placement
        ok_rows: List[Dict] = []
        fail_steps: List[int] = []
        t0 = time.perf_counter()
        for i in range(args.random_samples):
            # One generator per sample: sample i is reproducible from default_rng([random_seed, i]).
            rng = np.random.default_rng([args.random_seed, i])
            t_s = time.perf_counter()
            placed, success = random_rollout(problem, rng)
            if not success:
                fail_steps.append(len(placed))
                continue
            r = row_for(
                size, "random_grid", f"n{args.grid}", i, design, problem.to_placement(placed), time.perf_counter() - t_s
            )
            ok_rows.append(r)
        rand_time = time.perf_counter() - t0
        rows.extend(ok_rows)
        fast_vals = [r["fast_total"] for r in ok_rows]
        full_vals = [r["full_total"] for r in ok_rows]
        chip_sum["random"] = {
            "samples": args.random_samples,
            "success_rate": len(ok_rows) / args.random_samples,
            "failed_at_macro_index": describe([float(s) for s in fail_steps]),
            "fast": describe(fast_vals),
            "full": describe(full_vals),
            "full_share_mean": (
                {t: statistics.fmean(share(r)[t] for r in ok_rows) for t in (*TERMS, "hard_penalties")} if ok_rows else {}
            ),
            "seconds": rand_time,
        }
        # Reward normalisation for the RL env: fast cost of successful random rollouts.
        # Only usable with enough successes; otherwise left as None so the env refuses it.
        n_ok = len(fast_vals)
        sigma = chip_sum["random"]["fast"].get("std")
        usable = n_ok >= 30 and sigma is not None and sigma > 1e-9
        chip_sum["reward_norm"] = {
            "mu": chip_sum["random"]["fast"]["mean"] if usable else None,
            "sigma": sigma if usable else None,
            "n_successes": n_ok,
        }
        if not usable:
            print(f"WARNING: only {n_ok} successful random rollouts; reward_norm left empty", flush=True)
        print(
            f"random: success {len(ok_rows)}/{args.random_samples}; "
            f"fast mean={chip_sum['random']['fast'].get('mean', float('nan')):.2f} "
            f"min={chip_sum['random']['fast'].get('min', float('nan')):.2f}; "
            f"full mean={chip_sum['random']['full'].get('mean', float('nan')):.2f} ({rand_time:.1f}s)",
            flush=True,
        )

        # --- SA from Greedy, optimising the fast cost (as in PF22)
        variants = {"default": 1.0}
        if abs(size - 1000.0) > 1e-9:
            variants[f"scaled_x{size / 1000.0:g}"] = size / 1000.0
        chip_sum["sa"] = {}
        for vname, scale in variants.items():
            sa_rows = []
            for seed in args.sa_seeds:
                cfg = {
                    "iterations": args.sa_iterations,
                    "max_displacement": 80.0 * scale,
                    "min_displacement": 5.0 * scale,
                    "seed": seed,
                    "history_every": max(1, args.sa_iterations),
                }
                t0 = time.perf_counter()
                res = simulated_annealing.optimize(
                    design, initial_placement=g_place.copy(), cost_function=CostFunction(fast_mode=True), config=cfg
                )
                r = row_for(size, "greedy_sa", vname, seed, design, res["placement"], time.perf_counter() - t0)
                rows.append(r)
                sa_rows.append(r)
                print(
                    f"SA[{vname}] seed {seed}: no_overlap={r['no_overlap']:.0f} spacing_ok={r['legal']:.0f} "
                    f"(min dist {r['min_pair_distance']:.1f}) fast={r['fast_total']:.2f} "
                    f"full={r['full_total']:.2f} ({r['runtime_s']:.1f}s)",
                    flush=True,
                )
            chip_sum["sa"][vname] = {
                "no_overlap_runs": sum(r["no_overlap"] for r in sa_rows),
                "spacing_ok_runs": sum(r["legal"] for r in sa_rows),
                "runs": len(sa_rows),
                "fast": describe([r["fast_total"] for r in sa_rows]),
                "full": describe([r["full_total"] for r in sa_rows]),
                "full_share_mean": {t: statistics.fmean(share(r)[t] for r in sa_rows) for t in (*TERMS, "hard_penalties")},
            }
        summary["chips"][f"{size:g}"] = chip_sum

    # --- write outputs
    fieldnames: List[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(args.out / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    with open(args.out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote runs.csv and summary.json to {_portable(args.out)}")


if __name__ == "__main__":
    main()

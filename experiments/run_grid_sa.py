"""E5 control: SA on the RL's 20 x 20 grid, from the same starts as run_sa_from_rl.py.

    python experiments/run_grid_sa.py --chip 1000 --budgets 3000 30000

Answers "at the same resolution as the RL, how good is SA?". macro_rl.grid_sa is PF22's SA
moved onto the grid: same schedule and move mix, corners on grid anchors, legality = the RL
action mask (hard 10 um rule). Budget = cost evaluations = SA iterations, as in run_sa_from_rl.py.

Starts (each runs seeds 0, 1, 2 for every budget), all already on the grid:
    S1_grid_greedy  no-learning cost beam B = 1 (one-step Greedy on the grid; PF22's own
                    Greedy is off-grid, so it cannot start this SA)
    S2 dqn_beam, S3 ppo_sample, S4 random, S5 cost_beam: the same placements as run_sa_from_rl.py
Run experiments/run_search.py first. Output: experiments/results/grid_sa/c<chip>_h<hint>/
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_sa_from_rl  # noqa: E402
from macro_rl.core import GridProblem, evaluate, legality_report, load_design  # noqa: E402
from macro_rl.grid_sa import anchors, cells_from_placement, grid_simulated_annealing  # noqa: E402
from macro_rl.runutil import RESULTS_DIR, environment_info, write_json  # noqa: E402

HISTORY_EVERY = run_sa_from_rl.HISTORY_EVERY


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chip", type=float, default=1000.0, choices=[1000.0, 450.0])
    p.add_argument("--hint", type=int, default=1, choices=[0, 1], help="which trained runs to start from")
    p.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--budgets", type=int, nargs="+", default=[3000, 30000], help="cost evaluations per run")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="SA seeds")
    p.add_argument("--budget", type=int, default=64, help="B / K used to pick the RL and control starts")
    p.add_argument("--start-eval-seed", type=int, default=1000, help="eval seed of the PPO sampling start")
    p.add_argument("--search-dir", type=Path, default=RESULTS_DIR / "search")
    p.add_argument("--min-spacing", type=float, default=10.0)
    p.add_argument("--allow-missing", action="store_true", help="skip starts whose search.json is missing")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    args.budgets, args.seeds = (list(dict.fromkeys(x)) for x in (args.budgets, args.seeds))
    if any(b < 1 for b in args.budgets):
        p.error("--budgets must be positive")
    args.rules = "hard"  # read by run_sa_from_rl.collect_starts
    return args


def collect_starts(args, problem: GridProblem) -> List[Dict]:
    """run_sa_from_rl's starts, with S1 (off-grid PF22 Greedy) replaced by the grid Greedy."""
    starts = [s for s in run_sa_from_rl.collect_starts(args, problem) if s["group"] != "S1_greedy"]
    base = run_sa_from_rl._load(args.search_dir / f"baseline_c{args.chip:g}" / "search.json", args.allow_missing)
    if base:
        e = run_sa_from_rl._entry(base, "cost_beam", 1)
        placed = {k: problem.anchor(a) for k, a in enumerate(e["actions"])}
        # own group name: the continuous run's S1 is a different start (hard Greedy, off-grid)
        starts.insert(0, {"group": "S1_grid_greedy", "label": "grid_greedy", "source": "cost beam B=1 (grid Greedy)",
                          "placement": problem.to_placement(placed)})
    return starts


def main(argv=None) -> int:
    args = parse_args(argv)
    problem = GridProblem(load_design(args.chip), min_spacing=args.min_spacing)
    design = problem.design
    scale = args.chip / 1000.0
    starts = collect_starts(args, problem)
    if not starts:
        raise FileNotFoundError(f"no starts found under {args.search_dir}; run experiments/run_search.py first")
    print(f"{len(starts)} starts x {len(args.budgets)} budgets x {len(args.seeds)} seeds", flush=True)

    rows = []
    for st in starts:
        cells = cells_from_placement(problem, st["placement"])
        start_eval = evaluate(design, st["placement"])
        start_leg = legality_report(design, st["placement"], min_spacing=args.min_spacing)
        for budget in args.budgets:
            for seed in args.seeds:
                t0 = time.perf_counter()
                best, history, extra = grid_simulated_annealing(
                    problem, cells, iterations=budget, max_displacement=80.0 * scale,
                    min_displacement=5.0 * scale, seed=seed, history_every=HISTORY_EVERY)
                seconds = time.perf_counter() - t0
                final = problem.to_placement(anchors(problem, best))
                ev = evaluate(design, final)
                leg = legality_report(design, final, min_spacing=args.min_spacing)
                rows.append({
                    "group": st["group"], "label": st["label"], "source": st["source"],
                    "algo": "grid_sa", "budget": budget, "seed": seed,
                    "start_fast": start_eval["fast_total"], "start_full": start_eval["full_total"],
                    "start_legal": start_leg["legal"],
                    "final_fast": ev["fast_total"], "final_full": ev["full_total"],
                    "final_legal": leg["legal"], "final_min_pair_distance": leg.get("min_pair_distance"),
                    "rules": "hard_grid",
                    "acceptance_rate": extra["acceptance_rate"], "rejected_illegal": extra["rejected_illegal"],
                    "seconds": seconds,
                    "history": history,
                    "history_evals": run_sa_from_rl._history_evals(budget, HISTORY_EVERY, 1, True),
                    "final_cells": [list(best[k]) for k in range(problem.num_macros)],
                })
                r = rows[-1]
                if len(r["history"]) != len(r["history_evals"]):
                    raise RuntimeError("grid SA history does not match its evaluation counts")
                print(f"  {st['label']:>12} grid_sa{budget} seed {seed}: start {r['start_fast']:.2f} -> "
                      f"{r['final_fast']:.2f} legal={r['final_legal']:.0f} ({seconds:.1f}s)", flush=True)

    summary: Dict[str, Dict] = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        for budget in args.budgets:
            rs = [r for r in rows if r["group"] == group and r["budget"] == budget]
            finals = [r["final_fast"] for r in rs]
            summary.setdefault(group, {})[str(budget)] = {
                "runs": len(rs),
                "start_fast_mean": statistics.fmean(r["start_fast"] for r in rs),
                "final_fast_mean": statistics.fmean(finals),
                "final_fast_std": statistics.pstdev(finals) if len(finals) > 1 else 0.0,
                "final_fast_min": min(finals),
                "legal_runs": int(sum(r["final_legal"] for r in rs)),
            }

    out = args.out or RESULTS_DIR / "grid_sa" / f"c{args.chip:g}_h{args.hint}"
    out.mkdir(parents=True, exist_ok=True)
    recorded = {**vars(args), "search_dir": run_sa_from_rl.project_relative(args.search_dir),
                "out": run_sa_from_rl.project_relative(out)}
    write_json(out / "grid_sa.json", {"args": recorded, "environment": environment_info(), "summary": summary,
                                      "runs": rows})
    fields = [k for k in rows[0] if k not in ("history", "history_evals", "final_cells")]
    with open(out / "grid_sa_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for group, by_budget in summary.items():
        for budget, s in by_budget.items():
            print(f"grid_sa {group:>14} {budget:>6}: start {s['start_fast_mean']:.2f} -> {s['final_fast_mean']:.2f} "
                  f"± {s['final_fast_std']:.2f} (legal {s['legal_runs']}/{s['runs']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

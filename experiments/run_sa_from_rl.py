"""E5: RL placement as the starting point of PF22's SA (research plan, section 7).

    python experiments/run_sa_from_rl.py --chip 1000 --sa-iters 3000 30000

Starting points (each runs SA seeds 0, 1, 2 at every SA budget):
    S1 greedy       PF22 zone_greedy_placement
    S2 dqn_beam     DQN Q beam, B = 64, one per training seed        (search/dqn_c..._s<t>/search.json)
    S3 ppo_sample   PPO sampling best-of-64, eval seed 1000, per training seed
    S4 random       random best-of-64, eval seeds 1000/1001/1002     (search/baseline_c<chip>/search.json)
    S5 cost_beam    no-learning cost beam, B = 64

Run experiments/run_search.py first. SA itself is PF22's unmodified
``algorithms/simulated_annealing.optimize`` on the fast cost.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from macro_rl.core import GridProblem, evaluate, legality_report, load_design  # noqa: E402
from macro_rl.runutil import RESULTS_DIR, environment_info, write_json  # noqa: E402

from algorithms import greedy, simulated_annealing  # noqa: E402  (PF22, on sys.path via core)
from model.costs import CostFunction  # noqa: E402

HISTORY_EVERY = 500


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chip", type=float, default=1000.0, choices=[1000.0, 450.0])
    p.add_argument("--hint", type=int, default=1, choices=[0, 1], help="which trained runs to start from")
    p.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--sa-iters", type=int, nargs="+", default=[3000, 30000])
    p.add_argument("--sa-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--budget", type=int, default=64, help="B / K used to pick the RL and control starts")
    p.add_argument("--start-eval-seed", type=int, default=1000, help="eval seed of the PPO sampling start")
    p.add_argument("--search-dir", type=Path, default=RESULTS_DIR / "search")
    p.add_argument("--min-spacing", type=float, default=10.0)
    p.add_argument("--allow-missing", action="store_true", help="skip starts whose search.json is missing")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    if min(args.sa_iters) < 1:
        p.error("--sa-iters must be >= 1")
    return args


def _load(path: Path, allow_missing: bool) -> Optional[Dict]:
    if not path.is_file():
        if allow_missing:
            print(f"  missing {path}, skipped", flush=True)
            return None
        raise FileNotFoundError(f"{path} not found; run experiments/run_search.py first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _entry(search: Dict, method: str, budget: int, eval_seed: Optional[int] = None) -> Dict:
    m = search["methods"][method]
    if eval_seed is not None:
        m = m[str(eval_seed)]
    e = m[str(budget)]
    if not e["success"]:
        raise ValueError(f"{method} B/K={budget} has no successful placement")
    return e


def collect_starts(args, problem: GridProblem) -> List[Dict]:
    """Each start: {group, label, placement, source}."""
    chip = f"c{args.chip:g}"
    starts = [{
        "group": "S1_greedy",
        "label": "pf22_greedy",
        "placement": greedy.zone_greedy_placement(problem.design, spacing_um=10.0),
        "source": "PF22 zone_greedy_placement",
    }]

    def from_actions(group, label, entry, source):
        placed = {k: problem.anchor(a) for k, a in enumerate(entry["actions"])}
        starts.append({"group": group, "label": label, "placement": problem.to_placement(placed), "source": source})

    for t in args.train_seeds:
        d = _load(args.search_dir / f"dqn_{chip}_h{args.hint}_s{t}" / "search.json", args.allow_missing)
        if d:
            from_actions("S2_dqn_beam", f"dqn_s{t}", _entry(d, "q_beam", args.budget), f"Q beam B={args.budget}")
        p = _load(args.search_dir / f"ppo_{chip}_h{args.hint}_s{t}" / "search.json", args.allow_missing)
        if p:
            from_actions("S3_ppo_sample", f"ppo_s{t}",
                         _entry(p, "sample_best_of", args.budget, args.start_eval_seed),
                         f"PPO sampling best-of-{args.budget}, eval seed {args.start_eval_seed}")
    base = _load(args.search_dir / f"baseline_{chip}" / "search.json", args.allow_missing)
    if base:
        for s in sorted(base["methods"]["random_best_of"], key=int):
            from_actions("S4_random", f"random_e{s}", _entry(base, "random_best_of", args.budget, int(s)),
                         f"random best-of-{args.budget}, eval seed {s}")
        from_actions("S5_cost_beam", "cost_beam", _entry(base, "cost_beam", args.budget), f"cost beam B={args.budget}")
    return starts


def steps_to_reach(history: List[float], target: float) -> Optional[int]:
    """SA steps until the best cost first reaches ``target`` (history[0] is the start)."""
    for i, c in enumerate(history):
        if c <= target + 1e-9:
            return i * HISTORY_EVERY
    return None


def main(argv=None) -> int:
    args = parse_args(argv)
    problem = GridProblem(load_design(args.chip), min_spacing=args.min_spacing)
    design = problem.design
    scale = args.chip / 1000.0
    starts = collect_starts(args, problem)
    print(f"{len(starts)} starts x {len(args.sa_iters)} budgets x {len(args.sa_seeds)} SA seeds", flush=True)

    rows = []
    for st in starts:
        start_eval = evaluate(design, st["placement"])
        start_leg = legality_report(design, st["placement"], min_spacing=args.min_spacing)
        for iters in args.sa_iters:
            for seed in args.sa_seeds:
                cfg = {
                    "iterations": iters,
                    "initial_temperature": 10.0,
                    "final_temperature": 0.05,
                    "max_displacement": 80.0 * scale,
                    "min_displacement": 5.0 * scale,
                    "swap_probability": 0.15,
                    "seed": seed,
                    "history_every": HISTORY_EVERY,
                }
                t0 = time.perf_counter()
                res = simulated_annealing.optimize(
                    design, initial_placement=st["placement"].copy(), cost_function=CostFunction(fast_mode=True), config=cfg
                )
                seconds = time.perf_counter() - t0
                ev = evaluate(design, res["placement"])
                leg = legality_report(design, res["placement"], min_spacing=args.min_spacing)
                rows.append({
                    "group": st["group"], "label": st["label"], "source": st["source"],
                    "sa_iters": iters, "sa_seed": seed,
                    "start_fast": start_eval["fast_total"], "start_full": start_eval["full_total"],
                    "start_legal": start_leg["legal"],
                    "final_fast": ev["fast_total"], "final_full": ev["full_total"],
                    "final_legal": leg["legal"], "final_no_overlap": float(leg["overlap_area"] <= 1e-9),
                    "final_min_pair_distance": leg.get("min_pair_distance"),
                    "seconds": seconds, "history": res["history"],
                })
                print(f"  {st['label']:>12} SA{iters} seed {seed}: start {start_eval['fast_total']:.2f} -> "
                      f"{ev['fast_total']:.2f} legal={leg['legal']:.0f} ({seconds:.1f}s)", flush=True)

    # summary per (group, budget); steps to reach S1's mean final cost at the same budget
    summary: Dict[str, Dict] = {}
    for iters in args.sa_iters:
        s1 = [r["final_fast"] for r in rows if r["group"] == "S1_greedy" and r["sa_iters"] == iters]
        target = statistics.fmean(s1) if s1 else None
        for group in dict.fromkeys(r["group"] for r in rows):
            rs = [r for r in rows if r["group"] == group and r["sa_iters"] == iters]
            finals = [r["final_fast"] for r in rs]
            reach = [steps_to_reach(r["history"], target) for r in rs] if target is not None else []
            summary.setdefault(group, {})[str(iters)] = {
                "runs": len(rs),
                "start_fast_mean": statistics.fmean(r["start_fast"] for r in rs),
                "final_fast_mean": statistics.fmean(finals),
                "final_fast_std": statistics.pstdev(finals) if len(finals) > 1 else 0.0,
                "final_fast_min": min(finals),
                "final_full_mean": statistics.fmean(r["final_full"] for r in rs),
                "legal_runs": int(sum(r["final_legal"] for r in rs)),
                "target_s1_mean_final": target,
                "reached_target_runs": sum(x is not None for x in reach),
                "steps_to_target_mean": statistics.fmean([x for x in reach if x is not None]) if any(x is not None for x in reach) else None,
            }

    out = args.out or RESULTS_DIR / "sa_from_rl" / f"c{args.chip:g}_h{args.hint}"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "sa.json", {"args": vars(args), "environment": environment_info(), "summary": summary, "runs": rows})
    fields = [k for k in rows[0] if k != "history"]
    with open(out / "sa_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for group, by_iters in summary.items():
        for iters, s in by_iters.items():
            print(f"{group:>14} SA{iters}: start {s['start_fast_mean']:.2f} -> {s['final_fast_mean']:.2f} "
                  f"± {s['final_fast_std']:.2f} (legal {s['legal_runs']}/{s['runs']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

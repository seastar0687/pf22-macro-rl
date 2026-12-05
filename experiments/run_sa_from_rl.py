"""E5: RL placement as the starting point of PF22's SA, Tabu search and GA (research plan, section 7).

    python experiments/run_sa_from_rl.py --chip 1000 --algos sa tabu ga --budgets 3000 30000 --rules hard

Budget = number of cost evaluations, the same unit for all three algorithms
(SA: iterations; Tabu: iterations x 30 neighbours; GA: generations x population 40),
so every budget must be a multiple of 120. Otherwise PF22's default settings.

Rules:
    hard (default)  every macro pair >= --min-spacing apart, as the RL action mask enforces.
                    The algorithms get macro_rl.hard_rules.HardSpacingCost (illegal placements
                    cost +inf and are never kept); every start must already be legal.
    soft            PF22 as published: spacing is only a penalty term in the cost.

Starting points (each runs seeds 0, 1, 2 for every algorithm and budget):
    S1 greedy       PF22 zone_greedy_placement (hard: hard_rules.hard_zone_greedy_placement)
    S2 dqn_beam     DQN Q beam, B = 64, one per training seed        (search/dqn_c..._s<t>/search.json)
    S3 ppo_sample   PPO sampling best-of-64, eval seed 1000, per training seed
    S4 random       random best-of-64, eval seeds 1000/1001/1002     (search/baseline_c<chip>/search.json)
    S5 cost_beam    no-learning cost beam, B = 64

Run experiments/run_search.py first. The algorithms are PF22's unmodified
``algorithms/{simulated_annealing,tabu_search,genetic_algorithm}.optimize`` on the fast cost.
(GA keeps the start in its first population; PF22's perturbation width there, 120 um, is fixed.)
Output: experiments/results/sa_from_rl/c<chip>_h<hint>_<rules>/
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

from macro_rl.core import PROJECT_ROOT, GridProblem, evaluate, legality_report, load_design  # noqa: E402
from macro_rl.hard_rules import HardSpacingCost, hard_zone_greedy_placement  # noqa: E402
from macro_rl.runutil import RESULTS_DIR, environment_info, write_json  # noqa: E402

from algorithms import genetic_algorithm, greedy, simulated_annealing, tabu_search  # noqa: E402  (PF22)
from model.costs import CostFunction  # noqa: E402

ALGOS = ("sa", "tabu", "ga")
HISTORY_EVERY = 500  # SA history interval (iterations = evaluations)
TABU_NEIGHBORS = 30  # PF22 default
GA_POPULATION = 40  # PF22 default
BUDGET_UNIT = 120  # lcm(30, 40): budgets map to whole Tabu iterations and GA generations


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chip", type=float, default=1000.0, choices=[1000.0, 450.0])
    p.add_argument("--hint", type=int, default=1, choices=[0, 1], help="which trained runs to start from")
    p.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--algos", nargs="+", choices=ALGOS, default=list(ALGOS))
    p.add_argument("--budgets", type=int, nargs="+", default=[3000, 30000], help="cost evaluations per run")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the search algorithm")
    p.add_argument("--budget", type=int, default=64, help="B / K used to pick the RL and control starts")
    p.add_argument("--start-eval-seed", type=int, default=1000, help="eval seed of the PPO sampling start")
    p.add_argument("--search-dir", type=Path, default=RESULTS_DIR / "search")
    p.add_argument("--min-spacing", type=float, default=10.0)
    p.add_argument("--rules", choices=["hard", "soft"], default="hard",
                   help="hard: SA and Greedy keep every pair >= --min-spacing; soft: PF22 as published")
    p.add_argument("--allow-missing", action="store_true", help="skip starts whose search.json is missing")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    args.algos, args.budgets, args.seeds = (list(dict.fromkeys(x)) for x in (args.algos, args.budgets, args.seeds))
    if any(b < BUDGET_UNIT or b % BUDGET_UNIT for b in args.budgets):
        p.error(f"--budgets must be positive multiples of {BUDGET_UNIT}")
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


def collect_starts(args, problem: GridProblem, skipped: Optional[List[Dict]] = None) -> List[Dict]:
    """Each start: {group, label, placement, source}.

    The hard Greedy can fail (no legal candidate on PF22's grid for some macro, e.g. on
    the 450 um chip): then S1 is left out and, if ``skipped`` is given, the reason is
    appended to it.
    """
    chip = f"c{args.chip:g}"
    starts: List[Dict] = []
    if args.rules == "hard":
        try:
            starts.append({"group": "S1_greedy", "label": "hard_greedy",
                           "source": "PF22 zone Greedy, illegal candidates skipped",
                           "placement": hard_zone_greedy_placement(problem.design, min_spacing=args.min_spacing)})
        except RuntimeError as e:
            print(f"  S1 greedy skipped: {e}", flush=True)
            if skipped is not None:
                skipped.append({"group": "S1_greedy", "label": "hard_greedy", "reason": str(e)})
    else:
        starts.append({"group": "S1_greedy", "label": "pf22_greedy", "source": "PF22 zone_greedy_placement",
                       "placement": greedy.zone_greedy_placement(problem.design, spacing_um=args.min_spacing)})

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


def project_relative(path: Path) -> str:
    """Path relative to the project root when inside it, so committed results hold no local paths."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:  # outside the project (e.g. a test's tmp folder)
        return str(p)


def evals_to_reach(history: List[float], target: float, history_evals: List[int]) -> Optional[int]:
    """Cost evaluations until the best cost first reaches ``target`` (to the history's resolution)."""
    for c, n in zip(history, history_evals):
        if c <= target + 1e-9:
            return n
    return None


def _history_evals(steps: int, every: int, evals_per_step: int, with_start: bool) -> List[int]:
    """Cost evaluations at each PF22 history entry: an entry after every ``every`` steps and
    after the last step (plus the start, for SA and Tabu). The one evaluation of the start
    each PF22 algorithm makes before its loop is not counted."""
    points = [it for it in range(1, steps + 1) if it % every == 0 or it == steps]
    return ([0] if with_start else []) + [it * evals_per_step for it in points]


def algo_config(algo: str, budget: int, seed: int, scale: float):
    """PF22 module, config for ``budget`` cost evaluations, and the evaluations at each history entry.

    PF22 defaults except the run length and the displacements (scaled with the chip like SA).
    SA: 1 evaluation per iteration, history = start + every 500 iterations.
    Tabu: 30 neighbours per iteration, history = start + every 20 iterations.
    GA: population 40 per generation, history every 5 generations (no start entry).
    """
    if algo == "sa":
        cfg = {"iterations": budget, "initial_temperature": 10.0, "final_temperature": 0.05,
               "max_displacement": 80.0 * scale, "min_displacement": 5.0 * scale, "swap_probability": 0.15,
               "seed": seed, "history_every": HISTORY_EVERY}
        return simulated_annealing, cfg, _history_evals(budget, HISTORY_EVERY, 1, True)
    if algo == "tabu":
        iters = budget // TABU_NEIGHBORS
        cfg = {"iterations": iters, "neighbors_per_iteration": TABU_NEIGHBORS, "tabu_tenure": 25,
               "max_displacement": 40.0 * scale, "min_displacement": 5.0 * scale, "swap_probability": 0.15,
               "seed": seed, "history_every": 20}
        return tabu_search, cfg, _history_evals(iters, 20, TABU_NEIGHBORS, True)
    if algo == "ga":
        gens = budget // GA_POPULATION
        cfg = {"generations": gens, "population_size": GA_POPULATION, "elite_count": 4,
               "mutation_rate": 0.25, "max_displacement": 80.0 * scale, "tournament_size": 3,
               "seed": seed, "history_every": 5}
        return genetic_algorithm, cfg, _history_evals(gens, 5, GA_POPULATION, False)
    raise ValueError(f"unknown algorithm {algo!r}")


def main(argv=None) -> int:
    args = parse_args(argv)
    problem = GridProblem(load_design(args.chip), min_spacing=args.min_spacing)
    design = problem.design
    scale = args.chip / 1000.0
    skipped: List[Dict] = []
    starts = collect_starts(args, problem, skipped)
    if not starts:
        raise FileNotFoundError("no starts found; run experiments/run_search.py first")
    print(f"{len(starts)} starts x {args.algos} x {len(args.budgets)} budgets x {len(args.seeds)} seeds", flush=True)

    rows = []
    for st in starts:
        start_eval = evaluate(design, st["placement"])
        start_leg = legality_report(design, st["placement"], min_spacing=args.min_spacing)
        if args.rules == "hard" and start_leg["legal"] != 1.0:
            # an illegal start costs +inf, so SA's first delta would be inf - inf = nan
            raise ValueError(f"start {st['label']} breaks the hard rules: {start_leg}")
        for algo in args.algos:
            for budget in args.budgets:
                for seed in args.seeds:
                    module, cfg, hist_evals = algo_config(algo, budget, seed, scale)
                    cost_fn = HardSpacingCost(args.min_spacing) if args.rules == "hard" else CostFunction(fast_mode=True)
                    t0 = time.perf_counter()
                    res = module.optimize(design, initial_placement=st["placement"].copy(), cost_function=cost_fn,
                                          config=cfg)
                    seconds = time.perf_counter() - t0
                    rows.append(_row(args, st, start_eval, start_leg, algo, budget, seed, res, cost_fn, seconds,
                                     design, hist_evals))
                    r = rows[-1]
                    print(f"  {st['label']:>12} {algo}{budget} seed {seed}: start {r['start_fast']:.2f} -> "
                          f"{r['final_fast']:.2f} legal={r['final_legal']:.0f} ({seconds:.1f}s)", flush=True)

    # summary per (algo, group, budget); evaluations to reach S1's mean final cost (same algo, budget)
    summary: Dict[str, Dict] = {}
    for algo in args.algos:
        for budget in args.budgets:
            s1 = [r["final_fast"] for r in rows
                  if r["group"] == "S1_greedy" and r["algo"] == algo and r["budget"] == budget]
            target = statistics.fmean(s1) if s1 else None
            for group in dict.fromkeys(r["group"] for r in rows):
                rs = [r for r in rows if r["group"] == group and r["algo"] == algo and r["budget"] == budget]
                finals = [r["final_fast"] for r in rs]
                reach = [evals_to_reach(r["history"], target, r["history_evals"]) for r in rs] if target is not None else []
                hit = [x for x in reach if x is not None]
                summary.setdefault(algo, {}).setdefault(group, {})[str(budget)] = {
                    "runs": len(rs),
                    "start_fast_mean": statistics.fmean(r["start_fast"] for r in rs),
                    "final_fast_mean": statistics.fmean(finals),
                    "final_fast_std": statistics.pstdev(finals) if len(finals) > 1 else 0.0,
                    "final_fast_min": min(finals),
                    "final_full_mean": statistics.fmean(r["final_full"] for r in rs),
                    "legal_runs": int(sum(r["final_legal"] for r in rs)),
                    "rules": args.rules,  # S1 (and so the target) differs between hard and soft
                    "target_s1_mean_final": target,
                    "reached_target_runs": len(hit),
                    "evals_to_target_mean": statistics.fmean(hit) if hit else None,
                }

    out = args.out or RESULTS_DIR / "sa_from_rl" / f"c{args.chip:g}_h{args.hint}_{args.rules}"
    out.mkdir(parents=True, exist_ok=True)
    recorded = {**vars(args), "search_dir": project_relative(args.search_dir), "out": project_relative(out)}
    write_json(out / "sa.json", {"args": recorded, "environment": environment_info(), "skipped_starts": skipped,
                                 "summary": summary, "runs": rows})
    fields = [k for k in rows[0] if k not in ("history", "history_evals")]
    with open(out / "sa_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for algo, by_group in summary.items():
        for group, by_budget in by_group.items():
            for budget, s in by_budget.items():
                print(f"{algo:>4} {group:>14} {budget:>6}: start {s['start_fast_mean']:.2f} -> {s['final_fast_mean']:.2f} "
                      f"± {s['final_fast_std']:.2f} (legal {s['legal_runs']}/{s['runs']})")
    print(f"wrote {out}")
    return 0


def _row(args, st, start_eval, start_leg, algo, budget, seed, res, cost_fn, seconds, design, hist_evals) -> Dict:
    if len(hist_evals) != len(res["history"]):
        raise RuntimeError(f"{algo}: history has {len(res['history'])} entries, expected {len(hist_evals)}")
    ev = evaluate(design, res["placement"])
    leg = legality_report(design, res["placement"], min_spacing=args.min_spacing)
    return {
        "group": st["group"], "label": st["label"], "source": st["source"],
        "algo": algo, "budget": budget, "seed": seed,
        "start_fast": start_eval["fast_total"], "start_full": start_eval["full_total"],
        "start_legal": start_leg["legal"],
        "final_fast": ev["fast_total"], "final_full": ev["full_total"],
        "final_legal": leg["legal"], "final_no_overlap": float(leg["overlap_area"] <= 1e-9),
        "final_min_pair_distance": leg.get("min_pair_distance"),
        "rules": args.rules,
        "acceptance_rate": res["extra"].get("acceptance_rate"),
        "rejected_illegal": getattr(cost_fn, "rejected", None),
        "seconds": seconds,
        "history": res["history"],
        "history_evals": hist_evals,
    }


if __name__ == "__main__":
    raise SystemExit(main())

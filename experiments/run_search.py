"""E2/E3: deterministic placement and equal-budget curves (research plan, sections 6 and 9.2).

Trained run (DQN: Q beam + Boltzmann best-of-K; PPO: sampling best-of-K + log-prob beam):
    python experiments/run_search.py --run experiments/results/main/dqn_c1000_h1_s0
No-learning controls (cost beam + random best-of-K):
    python experiments/run_search.py --baseline --chip 1000

Writes experiments/results/search/<run_id or baseline_c<chip>>/search.json. Every entry has the
best placement's actions, its fast cost, full cost and legality, and the evaluation budget.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from macro_rl.core import PROJECT_ROOT, GridProblem, evaluate, legality_report, load_design  # noqa: E402
from macro_rl.env import EnvConfig, load_reward_norm  # noqa: E402
from macro_rl.models import load_run  # noqa: E402
from macro_rl.runutil import RESULTS_DIR, SUMMARY_JSON, environment_info, write_json  # noqa: E402
from macro_rl.search import beam_search, best_of_k_curve, uniform_score_fn  # noqa: E402

DEFAULT_BUDGETS = [1, 4, 16, 64, 256, 1024]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="trained run folder (config.json + model.pt)")
    src.add_argument("--baseline", action="store_true", help="cost beam + random best-of-K (no model)")
    p.add_argument("--chip", type=float, default=1000.0, help="--baseline only")
    p.add_argument("--min-spacing", type=float, default=10.0, help="--baseline only")
    p.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    # tau chosen on the tuning seed (pilot P3, eval seeds 100-102, best-of-64 mean):
    # 0.02 -> 69.5, 0.05 -> 86.5, 0.1 -> 109.1  (2026-12-02)
    p.add_argument("--tau", type=float, default=0.02, help="DQN Boltzmann temperature")
    p.add_argument("--no-logp-beam", action="store_true", help="skip the optional PPO log-prob beam")
    p.add_argument("--eval-chip", type=float, default=None, choices=[1000.0, 450.0],
                   help="--run only: place on this chip instead of the training chip (zero-shot transfer)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=None, help="default: experiments/results/search/<name>")
    args = p.parse_args(argv)
    if min(args.budgets) < 1 or args.tau <= 0:
        p.error("budgets must be >= 1 and --tau > 0")
    if args.eval_chip is not None and args.baseline:
        p.error("--eval-chip only applies to --run (use --chip with --baseline)")
    args.budgets = sorted(set(args.budgets))
    return args


def describe(problem: GridProblem, rec: dict) -> dict:
    """Attach full cost and legality of the record's placement (if it succeeded)."""
    out = {k: v for k, v in rec.items()}
    if rec.get("success"):
        placed = {k: problem.anchor(a) for k, a in enumerate(rec["actions"])}
        placement = problem.to_placement(placed)
        ev = evaluate(problem.design, placement)
        leg = legality_report(problem.design, placement, min_spacing=problem.min_spacing)
        out.update(full_cost=ev["full_total"], pf22_fast_cost=ev["fast_total"], legal=leg["legal"],
                   min_pair_distance=leg.get("min_pair_distance"))
    return out


def run_beams(name, config, problem, scorer, score_fn, budgets):
    rows = {}
    for b in budgets:
        rec = beam_search(config, problem, b, scorer, score_fn)
        rows[int(b)] = describe(problem, rec)
        print(f"  {name} B={b}: fast={rec['fast_cost']} completed={rec['completed']} ({rec['seconds']:.1f}s)", flush=True)
    return rows


def run_best_of(name, config, problem, score_fn, budgets, temperature, seeds):
    per_seed = {}
    for s in seeds:
        curve = best_of_k_curve(config, problem, score_fn, budgets, temperature, np.random.default_rng(s))
        per_seed[int(s)] = {k: describe(problem, v) for k, v in curve.items()}
        best = curve[max(budgets)]["fast_cost"]
        print(f"  {name} seed {s}: best-of-{max(budgets)} fast={best}", flush=True)
    return per_seed


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    result = {"args": vars(args), "environment": environment_info(), "methods": {}}

    if args.baseline:
        mu, sigma = load_reward_norm(SUMMARY_JSON, args.chip)
        config = EnvConfig(chip_size=args.chip, reward_mode="dense", reward_mu=mu, reward_sigma=sigma,
                           min_spacing=args.min_spacing)
        problem = GridProblem(load_design(args.chip), n=config.grid, min_spacing=config.min_spacing)
        name = f"baseline_c{args.chip:g}"
        result["methods"]["cost_beam"] = run_beams("cost beam", config, problem, "cost", None, args.budgets)
        result["methods"]["random_best_of"] = run_best_of(
            "random", config, problem, uniform_score_fn(problem.n * problem.n), args.budgets, 1.0, args.eval_seeds
        )
    else:
        algo, config, problem, score_fn, run_cfg = load_run(args.run, args.device)
        name = run_cfg["run_id"]
        if args.eval_chip is not None and args.eval_chip != config.chip_size:
            # Zero-shot: same network on another chip. The reward scale (mu, sigma) stays the
            # training one, so G and the network's Q-values remain in the same units.
            config = dataclasses.replace(config, chip_size=args.eval_chip)
            problem = GridProblem(load_design(config.chip_size), n=config.grid, min_spacing=config.min_spacing)
            name = f"{name}_on_c{args.eval_chip:g}"
            result["eval_chip"] = args.eval_chip
        run_path = Path(args.run).resolve()
        try:
            result["run"] = str(run_path.relative_to(PROJECT_ROOT))
        except ValueError:  # run folder outside the project
            result["run"] = str(run_path)
        if algo == "dqn":
            result["methods"]["q_beam"] = run_beams("Q beam", config, problem, "q", score_fn, args.budgets)
            result["methods"]["boltzmann_best_of"] = run_best_of(
                "Boltzmann", config, problem, score_fn, args.budgets, args.tau, args.eval_seeds
            )
        else:
            result["methods"]["sample_best_of"] = run_best_of(
                "PPO sampling", config, problem, score_fn, args.budgets, 1.0, args.eval_seeds
            )
            if not args.no_logp_beam:
                result["methods"]["logp_beam"] = run_beams("log-prob beam", config, problem, "logp", score_fn, args.budgets)

    result["seconds"] = time.perf_counter() - t0
    out = args.out or RESULTS_DIR / "search" / name
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "search.json", result)
    print(f"wrote {out / 'search.json'} ({result['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

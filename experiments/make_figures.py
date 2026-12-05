"""Figures and tables for the slides, from the finished results (no training, no GPU).

    python experiments/make_figures.py            # writes experiments/results/figures/

Reads experiments/results/{main,search,sa_from_rl}/. Figures (PNG, 200 dpi, white background):
    fig1_learning_curves      greedy-policy fast cost during training (mean of 3 seeds, band = min..max)
    fig2_budget_curves        best fast cost vs number of placements tried (E3): 1000 um, 450 um, zero-shot
    fig3_optimizers_c<chip>   SA / Tabu / GA from each start, 3k and 30k cost evaluations (E5, hard rules)
    fig4_convergence_c<chip>  best cost vs cost evaluations, 30k budget (E5, hard rules)
    fig5_placements_c<chip>   example placements: no learning, RL, RL/Greedy + optimizer
Tables (Markdown + CSV) go to figures/tables/, including grid_sa_c<chip> (SA on the RL grid vs
PF22's continuous SA, from experiments/results/grid_sa/). Lower fast cost is better everywhere.

The two optimizer placements in fig5 are re-run from the recorded start, algorithm, budget
and seed (sa.json stores costs, not positions); the script stops if a re-run does not
reproduce the recorded cost.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_sa_from_rl  # noqa: E402
from macro_rl.core import GridProblem, evaluate, legality_report, load_design  # noqa: E402
from macro_rl.hard_rules import HardSpacingCost, hard_zone_greedy_placement  # noqa: E402
from macro_rl.runutil import RESULTS_DIR  # noqa: E402

from algorithms import greedy  # noqa: E402  (PF22)

# Colour follows the entity in every figure. Three hues validated all-pairs (dataviz reference
# palette, light mode); Greedy and random are neutrals told apart by line style.
COLORS = {
    "dqn": "#2a78d6",
    "ppo": "#eb6834",
    "cost_beam": "#1baf7a",
    "greedy": "#52514e",
    "random": "#a3a29c",
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ALGO_NAMES = {"sa": "SA", "tabu": "Tabu search", "ga": "GA"}
GROUPS = [  # E5 start groups: (group, label, colour key, marker)
    ("S1_greedy", "Greedy (hard 10 µm)", "greedy", "s"),
    ("S2_dqn_beam", "DQN Q beam (B=64)", "dqn", "o"),
    ("S3_ppo_sample", "PPO sampling (K=64)", "ppo", "o"),
    ("S5_cost_beam", "Cost beam (B=64, no learning)", "cost_beam", "D"),
    ("S4_random", "Random best-of-64", "random", "v"),
]
SHORT = {"L2_cache_bank": "L2", "Memory_controller": "MemCtl", "L1_cache_bank": "L1", "IO_block": "IO",
         "MMU": "MMU", "NoC_router": "NoC", "ALU_cluster": "ALU", "FPU_unit": "FPU", "Register_file": "RF",
         "LSU": "LSU", "Control_unit": "Ctrl", "PMU": "PMU", "PLL": "PLL"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=RESULTS_DIR)
    p.add_argument("--out", type=Path, default=None, help="default: <results>/figures")
    return p.parse_args(argv)


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10, "legend.fontsize": 9, "legend.frameon": False, "font.size": 10,
        "lines.linewidth": 2.0, "lines.markersize": 6,
    })


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def load_json(path: Path) -> Dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_table(out: Path, name: str, header: Sequence[str], rows: List[Sequence], note: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if note:
        lines += ["", note]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / name}.md/.csv")


def fmt(mean: Optional[float], std: Optional[float] = None) -> str:
    if mean is None:
        return "—"
    return f"{mean:.1f}" if std is None else f"{mean:.1f} ± {std:.1f}"


# ----------------------------------------------------------------------- fig1 learning curves
def read_progress(path: Path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    steps = np.array([float(r["env_steps"]) for r in rows])
    cost = np.array([float(r["det_fast_cost"]) if float(r["det_success"]) == 1.0 else np.nan for r in rows])
    return steps, cost


def fig_learning(results: Path, out: Path, tables: Path) -> None:
    panels = [("c1000", 1, "1000 µm chip, wire hint on"), ("c1000", 0, "1000 µm chip, wire hint off"),
              ("c450", 1, "450 µm chip, wire hint on")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    rows = []
    for ax, (chip, hint, title) in zip(axes, panels):
        base = load_json(results / "search" / f"baseline_{chip}" / "search.json")
        beam1 = base["methods"]["cost_beam"]["1"]
        top = 0.0
        for algo in ("dqn", "ppo"):
            curves = []
            for s in (0, 1, 2):
                steps, cost = read_progress(results / "main" / f"{algo}_{chip}_h{hint}_s{s}" / "progress.csv")
                curves.append(cost)
            c = np.vstack(curves)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a step where every seed hit a dead end
                mean = np.nanmean(c, axis=0)
                lo, hi = np.nanmin(c, axis=0), np.nanmax(c, axis=0)
            x = steps / 1000
            ax.fill_between(x, lo, hi, color=COLORS[algo], alpha=0.15, linewidth=0)
            ax.plot(x, mean, color=COLORS[algo], label=f"{algo.upper()} (final {mean[-1]:.1f})")
            top = max(top, float(np.nanmax(hi[1:])))
            finals = c[:, -1]
            rows.append([f"{chip} h{hint}", algo.upper(), fmt(float(np.mean(finals)), float(np.std(finals))),
                         f"{np.min(finals):.1f}", f"{np.max(finals):.1f}"])
        if beam1.get("success"):
            ax.axhline(beam1["pf22_fast_cost"], color=COLORS["cost_beam"], linestyle="--", linewidth=1.5,
                       label=f"cost beam B=1 ({beam1['pf22_fast_cost']:.1f})")
        else:
            ax.plot([], [], color=COLORS["cost_beam"], linestyle="--", linewidth=1.5, label="cost beam B=1 (dead end)")
        ax.set_ylim(0, top * 1.08)
        ax.set_xlim(0, 510)
        ax.set_title(title)
        ax.set_xlabel("environment steps (thousands)")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("fast cost of one greedy placement")
    fig.suptitle("Learning curves: cost of the placement the policy makes with no search (lower is better)",
                 fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.03, "Line = mean of 3 training seeds, band = min to max. Evaluated every 25k steps; the "
             "step-0 point (random network, about 485 at 1000 µm) is above the axis; a dead end is left out.",
             fontsize=8.5, color=INK2)
    save(fig, out / "fig1_learning_curves.png")
    write_table(tables, "learning_final", ["setting", "algo", "final cost (mean ± std)", "min", "max"], rows,
                "Greedy-policy fast cost after 500k steps, 3 training seeds.")


# ----------------------------------------------------------------------- fig2 budget curves
def _cost(e: Dict) -> Optional[float]:
    return e.get("pf22_fast_cost") if e.get("success") else None


def budget_series(search: Dict, method: str):
    """{B: list of costs (None = dead end)} pooled over eval seeds for the best-of methods."""
    m = search["methods"][method]
    if method in ("q_beam", "logp_beam", "cost_beam"):
        return {int(b): [_cost(e)] for b, e in m.items()}
    out: Dict[int, List] = {}
    for per_seed in m.values():
        for b, e in per_seed.items():
            out.setdefault(int(b), []).append(_cost(e))
    return out


def pooled(searches: List[Dict], method: str):
    out: Dict[int, List] = {}
    for s in searches:
        for b, v in budget_series(s, method).items():
            out.setdefault(b, []).extend(v)
    return dict(sorted(out.items()))


SERIES = [  # (key, method, label, colour, linestyle, marker)
    ("dqn", "q_beam", "DQN Q beam", "dqn", "-", "o"),
    ("dqn", "boltzmann_best_of", "DQN Boltzmann best-of-K", "dqn", "--", "o"),
    ("ppo", "logp_beam", "PPO log-prob beam", "ppo", "-", "o"),
    ("ppo", "sample_best_of", "PPO sampling best-of-K", "ppo", "--", "o"),
    ("base", "cost_beam", "Cost beam (no learning)", "cost_beam", "-", "D"),
    ("base", "random_best_of", "Random best-of-K", "random", ":", "v"),
]


def fig_budget(results: Path, out: Path, tables: Path) -> None:
    S = results / "search"
    panels = [
        ("1000 µm chip (trained on 1000)", "c1000", [f"{{a}}_c1000_h1_s{s}" for s in (0, 1, 2)]),
        ("450 µm chip (trained on 450)", "c450", [f"{{a}}_c450_h1_s{s}" for s in (0, 1, 2)]),
        ("450 µm chip, zero-shot (trained on 1000)", "c450", [f"{{a}}_c1000_h1_s{s}_on_c450" for s in (0, 1, 2)]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    rows = []
    budgets_all = set()
    learned_ys: List[float] = []  # panel 1, every series except random: sets its zoomed y-range
    for i, (ax, (title, chip, pattern)) in enumerate(zip(axes, panels)):
        base = [load_json(S / f"baseline_{chip}" / "search.json")]
        src = {"base": base}
        for a in ("dqn", "ppo"):
            src[a] = [load_json(S / p.format(a=a) / "search.json") for p in pattern]
        for key, method, label, ck, ls, mk in SERIES:
            data = pooled(src[key], method)
            xs, ys, full = [], [], []
            for b, costs in data.items():
                ok = [c for c in costs if c is not None]
                budgets_all.add(b)
                rows.append([title, label, b, fmt(statistics.fmean(ok)) if ok else "—", f"{len(ok)}/{len(costs)}"])
                if ok:
                    xs.append(b)
                    ys.append(statistics.fmean(ok))
                    full.append(len(ok) == len(costs))
            if i == 0 and method != "random_best_of":
                learned_ys.extend(ys)
            ax.plot(xs, ys, color=COLORS[ck], linestyle=ls, label=label, zorder=3)
            for x, y, f in zip(xs, ys, full):
                ax.plot(x, y, marker=mk, color=COLORS[ck], markerfacecolor=COLORS[ck] if f else "white",
                        markeredgewidth=1.5, markersize=7, linestyle="none", zorder=4)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(budgets_all))
        ax.set_xticklabels([str(b) for b in sorted(budgets_all)])
        ax.set_title(title)
        ax.set_xlabel("placements tried (beam width B or samples K)")
        if i == 0:
            ax.set_ylabel("best fast cost found")
    axes[2].set_ylim(axes[1].get_ylim()[0], max(axes[1].get_ylim()[1], axes[2].get_ylim()[1]))
    axes[1].set_ylim(axes[2].get_ylim())
    # 1000 um: random best-of-K (150-305) would squash the other curves (45-85); zoom to them and say so.
    rnd = [r for r in rows if r[0] == panels[0][0] and r[1] == "Random best-of-K" and r[3] != "—"]
    lo, hi = min(learned_ys), max(learned_ys)
    axes[0].set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
    axes[0].text(0.03, 0.97, f"Random best-of-K: {rnd[0][3]} (K={rnd[0][2]}) to {rnd[-1][3]} (K={rnd[-1][2]}),\n"
                 "above this axis", transform=axes[0].transAxes, va="top", fontsize=8.5, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Equal-budget search: best cost vs number of placements tried (lower is better)",
                 fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.12, "Mean over 3 training seeds (best-of-K: x 3 sampling seeds). Hollow marker = some runs "
             "hit a dead end at that budget; the mean is over the runs that finished. Panels 2 and 3 share the y-axis.",
             fontsize=8.5, color=INK2)
    save(fig, out / "fig2_budget_curves.png")
    write_table(tables, "budget_curves", ["panel", "method", "budget", "mean best cost", "finished runs"], rows,
                "Fast cost of the best placement found with the given number of placements (E3).")


# ----------------------------------------------------------------------- fig3/4 optimizers
def sa_rows(results: Path, chip: str) -> List[Dict]:
    return load_json(results / "sa_from_rl" / f"{chip}_h1_hard" / "sa.json")["runs"]


def sa_skipped(results: Path, chip: str) -> Dict[str, str]:
    """Starts run_sa_from_rl could not build (group -> reason), e.g. the hard Greedy on 450 um."""
    data = load_json(results / "sa_from_rl" / f"{chip}_h1_hard" / "sa.json")
    return {s["group"]: s["reason"] for s in data.get("skipped_starts", [])}


def fig_optimizers(results: Path, out: Path, tables: Path, chip: str) -> None:
    runs = sa_rows(results, chip)
    skipped = sa_skipped(results, chip)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    trows = []
    for ax, algo in zip(axes, ("sa", "tabu", "ga")):
        for yi, (group, label, ck, mk) in enumerate(GROUPS):
            rs = [r for r in runs if r["group"] == group and r["algo"] == algo]
            if not rs:
                if group in skipped:  # say why the row is empty
                    ax.annotate("no start: " + skipped[group].replace("hard Greedy: ", ""),
                                (0.02, len(GROUPS) - 1 - yi), xycoords=("axes fraction", "data"),
                                va="center", fontsize=8.5, color=INK2)
                    trows.append([ALGO_NAMES[algo], label, "no start", "—", "—", 0, "—"])
                continue
            start = statistics.fmean(r["start_fast"] for r in rs if r["budget"] == 3000)
            m3 = [r["final_fast"] for r in rs if r["budget"] == 3000]
            m30 = [r["final_fast"] for r in rs if r["budget"] == 30000]
            y = len(GROUPS) - 1 - yi
            ax.plot([start, statistics.fmean(m30)], [y, y], color=COLORS[ck], linewidth=1.2, alpha=0.5, zorder=1)
            ax.plot(start, y, marker="|", color=INK2, markersize=14, markeredgewidth=2, zorder=2)
            ax.plot(statistics.fmean(m3), y, marker=mk, color=COLORS[ck], markerfacecolor="white",
                    markeredgewidth=1.8, markersize=8, linestyle="none", zorder=3)
            ax.plot(statistics.fmean(m30), y, marker=mk, color=COLORS[ck], markersize=8, linestyle="none", zorder=4)
            ax.annotate(f"{statistics.fmean(m30):.1f}", (statistics.fmean(m30), y), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK)
            trows.append([ALGO_NAMES[algo], label, fmt(start), fmt(statistics.fmean(m3), statistics.pstdev(m3)),
                          fmt(statistics.fmean(m30), statistics.pstdev(m30)), len(m30),
                          f"{int(sum(r['final_legal'] for r in rs))}/{len(rs)}"])  # rs = both budgets
        ax.set_title(ALGO_NAMES[algo])
        ax.set_xlabel("fast cost (lower is better)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(left=0)
    axes[0].set_yticks(range(len(GROUPS)))
    axes[0].set_yticklabels([g[1] for g in reversed(GROUPS)])
    axes[0].set_ylim(-0.6, len(GROUPS) - 0.4)
    legend = [plt.Line2D([], [], marker="|", color=INK2, markersize=12, markeredgewidth=2, linestyle="none",
                         label="start"),
              plt.Line2D([], [], marker="o", color=INK2, markerfacecolor="white", markeredgewidth=1.8,
                         linestyle="none", label="after 3,000 evaluations"),
              plt.Line2D([], [], marker="o", color=INK2, linestyle="none", label="after 30,000 evaluations (value shown)")]
    fig.legend(handles=legend, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    size = chip[1:]
    fig.suptitle(f"{size} µm chip: PF22 optimizers from each starting placement, hard 10 µm rule",
                 fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.13, "Same cost-evaluation budget for every algorithm (SA: iterations, Tabu: iterations x 30, "
             "GA: generations x 40). Means over optimizer seeds 0-2 (and the 3 RL training seeds / 3 random starts).",
             fontsize=8.5, color=INK2)
    save(fig, out / f"fig3_optimizers_{chip}.png")
    write_table(tables, f"optimizers_{chip}",
                ["algorithm", "start", "start cost", "3k evals (mean ± std)", "30k evals (mean ± std)",
                 "runs per budget", "legal final placements (3k + 30k runs)"], trows, f"{size} µm chip, hard 10 µm rule, wire hint on, fast cost (E5).")


GRID_GROUPS = [("S1_grid_greedy", "Grid Greedy (cost beam B=1)")] + [g[:2] for g in GROUPS]


def table_grid_sa(results: Path, tables: Path, chip: str) -> None:
    """SA on the RL grid (run_grid_sa.py) next to PF22's continuous SA, same starts and budgets."""
    path = results / "grid_sa" / f"{chip}_h1" / "grid_sa.json"
    if not path.is_file():
        print(f"skip grid SA table: {path} not found")
        return
    grid = load_json(path)["runs"]
    cont = [r for r in sa_rows(results, chip) if r["algo"] == "sa"]
    rows = []
    for group, label in GRID_GROUPS:
        g = [r for r in grid if r["group"] == group]
        c = [r for r in cont if r["group"] == group]
        if not g and not c:
            continue

        def cell(rs, budget):
            xs = [r["final_fast"] for r in rs if r["budget"] == budget]
            return fmt(statistics.fmean(xs), statistics.pstdev(xs)) if xs else "—"

        start = statistics.fmean(r["start_fast"] for r in (g or c))
        legal = [r["final_legal"] for r in g]
        rows.append([label, fmt(start), cell(g, 3000), cell(g, 30000), cell(c, 3000), cell(c, 30000),
                     f"{int(sum(legal))}/{len(legal)}" if legal else "—"])
    write_table(tables, f"grid_sa_{chip}",
                ["start", "start cost", "grid SA 3k", "grid SA 30k", "continuous SA 3k", "continuous SA 30k",
                 "grid SA legal runs"], rows,
                f"{chip[1:]} µm chip, hard 10 µm rule, fast cost, mean ± std over SA seeds 0-2 (and the 3 RL / random "
                "starts). Grid SA keeps every corner on the RL's 20 x 20 grid; continuous SA is PF22's. "
                "The Greedy rows are different starts: grid SA cannot start from PF22's off-grid Greedy.")


def fig_convergence(results: Path, out: Path, chip: str) -> None:
    runs = sa_rows(results, chip)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, algo in zip(axes, ("sa", "tabu", "ga")):
        for group, label, ck, mk in GROUPS:
            rs = [r for r in runs if r["group"] == group and r["algo"] == algo and r["budget"] == 30000]
            if not rs:
                continue
            ev = rs[0]["history_evals"]
            if any(r["history_evals"] != ev for r in rs):
                raise RuntimeError(f"{group} {algo}: history points differ between runs")
            h = np.array([r["history"] for r in rs], dtype=float)
            x = np.maximum(np.array(ev, dtype=float), 1.0)  # the start (0 evaluations) sits at x = 1
            ls = {"greedy": "--", "random": ":"}.get(ck, "-")
            ax.plot(x, h.mean(axis=0), color=COLORS[ck], linestyle=ls, label=label)
        ax.set_xscale("log")
        ax.set_title(ALGO_NAMES[algo])
        ax.set_xlabel("cost evaluations (log scale; start at 1)")
    axes[0].set_ylabel("best fast cost so far")
    top = max(r["start_fast"] for r in runs if r["group"] != "S1_greedy")
    axes[0].set_ylim(0, top * 1.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07))
    size = chip[1:]
    fig.suptitle(f"{size} µm chip: how fast each start reaches a good placement (30k budget, hard 10 µm rule)",
                 fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.13, "Mean of best-so-far cost over seeds. GA records no start point (its first entry is "
             "after 5 generations). The y-axis is cut above the highest RL/control start; Greedy may start above it.",
             fontsize=8.5, color=INK2)
    save(fig, out / f"fig4_convergence_{chip}.png")


# ----------------------------------------------------------------------- fig5 placements
def start_name(label: str) -> str:
    """E5 start label (hard_greedy, dqn_s2, ppo_s0, random_e1000, cost_beam) for a figure title."""
    if label.startswith(("dqn_s", "ppo_s")):
        return f"{label[:3].upper()} start (training seed {label[5:]})"
    if label.startswith("random_e"):
        return f"Random start (eval seed {label[8:]})"
    return {"hard_greedy": "Greedy start", "cost_beam": "Cost beam start"}.get(label, label)


def rerun(args_list: List[str], runs: List[Dict], pick: Dict, chip: float):
    """Re-run one recorded optimizer run and check it reproduces the recorded final cost."""
    args = run_sa_from_rl.parse_args(args_list)
    problem = GridProblem(load_design(chip), min_spacing=args.min_spacing)
    starts = {s["label"]: s for s in run_sa_from_rl.collect_starts(args, problem)}
    module, cfg, _ = run_sa_from_rl.algo_config(pick["algo"], pick["budget"], pick["seed"], chip / 1000.0)
    res = module.optimize(problem.design, initial_placement=starts[pick["label"]]["placement"].copy(),
                          cost_function=HardSpacingCost(args.min_spacing), config=cfg)
    got = evaluate(problem.design, res["placement"])["fast_total"]
    if not math.isclose(got, pick["final_fast"], rel_tol=1e-9, abs_tol=1e-9):
        raise RuntimeError(f"re-run of {pick['label']} {pick['algo']} gave {got}, recorded {pick['final_fast']}")
    return res["placement"]


def draw_placement(ax, design, placement, title: str, cost: float, legal: bool) -> None:
    W, H = design.chip_width, design.chip_height
    ax.add_patch(mpatches.Rectangle((0, 0), W, H, fill=False, edgecolor=INK2, linewidth=1.5))
    for net in design.nets:
        a, b = net.unique_macros()
        (xa, ya), (xb, yb) = placement.center(design, a), placement.center(design, b)
        ax.plot([xa, xb], [ya, yb], color=COLORS["ppo"], alpha=0.45, linewidth=0.4 + 0.35 * net.weight, zorder=1)
    for name, m in design.macros.items():
        x, y = placement.get_pos(name)
        ax.add_patch(mpatches.Rectangle((x, y), m.width, m.height, facecolor="#cde2fb", edgecolor=COLORS["dqn"],
                                        linewidth=1.0, zorder=2))
        ax.text(x + m.width / 2, y + m.height / 2, SHORT.get(name, name), ha="center", va="center",
                fontsize=7 if W >= 1000 else 6.5, color=INK, zorder=3)
    ax.set_xlim(-W * 0.02, W * 1.02)
    ax.set_ylim(-H * 0.02, H * 1.02)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{title}\nfast cost {cost:.1f}{'' if legal else ' (breaks 10 µm rule)'}", fontsize=10.5)


def fig_placements(results: Path, out: Path, chip: str) -> None:
    size = float(chip[1:])
    design = load_design(size)
    problem = GridProblem(design)
    S = results / "search"

    def from_actions(actions):
        return problem.to_placement({k: problem.anchor(a) for k, a in enumerate(actions)})

    def best_of(names, method, budget="64"):
        best = None
        for n in names:
            e = load_json(S / n / "search.json")["methods"][method][budget]
            if e.get("success") and (best is None or e["pf22_fast_cost"] < best["pf22_fast_cost"]):
                best = e
        return best

    base = load_json(S / f"baseline_{chip}" / "search.json")["methods"]["cost_beam"]["64"]
    dqn = best_of([f"dqn_{chip}_h1_s{s}" for s in (0, 1, 2)], "q_beam")
    ppo = best_of([f"ppo_{chip}_h1_s{s}" for s in (0, 1, 2)], "logp_beam")
    sa = load_json(results / "sa_from_rl" / f"{chip}_h1_hard" / "sa.json")
    runs, rec = sa["runs"], sa["args"]
    # rebuild the starts exactly as recorded (the search folder is this results tree)
    args_list = ["--chip", f"{rec['chip']:g}", "--hint", str(rec["hint"]), "--rules", rec["rules"],
                 "--budget", str(rec["budget"]), "--start-eval-seed", str(rec["start_eval_seed"]),
                 "--min-spacing", f"{rec['min_spacing']:g}", "--search-dir", str(S),
                 "--train-seeds", *[str(t) for t in rec["train_seeds"]]]

    def best_run(groups=None, algo=None):
        rs = [r for r in runs if r["budget"] == 30000 and (groups is None or r["group"] in groups)
              and (algo is None or r["algo"] == algo)]
        return min(rs, key=lambda r: r["final_fast"]) if rs else None

    g_sa = best_run(("S1_greedy",), "sa")
    overall = best_run()
    if g_sa is not None:
        greedy_panels = [("Greedy, hard 10 µm rule", hard_zone_greedy_placement(design)),
                         ("Greedy + SA, 30k evaluations (best seed)", rerun(args_list, runs, g_sa, size))]
    else:  # the hard Greedy has no legal start here: show PF22's soft Greedy and the best RL-start SA run
        rl_sa = best_run(("S2_dqn_beam", "S3_ppo_sample"), "sa") or best_run(algo="sa")
        greedy_panels = [("Greedy, PF22 soft rule (hard rule: no legal start)", greedy.zone_greedy_placement(design)),
                         (f"{start_name(rl_sa['label'])} + SA, 30k (best RL start)",
                          rerun(args_list, runs, rl_sa, size))]
    panels = [
        greedy_panels[0],
        ("Cost beam B=64 (no learning)", from_actions(base["actions"])),
        ("DQN Q beam B=64 (best seed)", from_actions(dqn["actions"])),
        ("PPO log-prob beam B=64 (best seed)", from_actions(ppo["actions"])),
        greedy_panels[1],
        (f"{start_name(overall['label'])} + {ALGO_NAMES[overall['algo']]}, 30k (best run)",
         rerun(args_list, runs, overall, size)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 10.6))
    for ax, (title, pl) in zip(axes.flat, panels):
        ev = evaluate(design, pl)
        leg = legality_report(design, pl, min_spacing=10.0)
        draw_placement(ax, design, pl, title, ev["fast_total"], leg["legal"] == 1.0)
    fig.suptitle(f"{size:g} µm chip: example placements (orange lines = nets, thicker = higher weight)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
    save(fig, out / f"fig5_placements_{chip}.png")


def main(argv=None) -> int:
    args = parse_args(argv)
    style()
    out = args.out or args.results / "figures"
    tables = out / "tables"
    fig_learning(args.results, out, tables)
    fig_budget(args.results, out, tables)
    for chip in ("c1000", "c450"):
        fig_optimizers(args.results, out, tables, chip)
        table_grid_sa(args.results, tables, chip)
        fig_convergence(args.results, out, chip)
        fig_placements(args.results, out, chip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

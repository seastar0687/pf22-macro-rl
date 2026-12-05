"""Tests for run_search.py (baseline mode) and run_sa_from_rl.py (SA / Tabu / GA) on a tiny budget."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_sa_from_rl  # noqa: E402
import run_search  # noqa: E402


def test_evals_to_reach():
    hist = [100.0, 80.0, 60.0, 59.0]
    evals = [0, 500, 1000, 1200]
    assert run_sa_from_rl.evals_to_reach(hist, 100.0, evals) == 0
    assert run_sa_from_rl.evals_to_reach(hist, 60.0, evals) == 1000
    assert run_sa_from_rl.evals_to_reach(hist, 10.0, evals) is None


def test_history_evals_match_pf22_and_the_budget():
    """The last history entry is after exactly ``budget`` evaluations for every algorithm."""
    for algo in run_sa_from_rl.ALGOS:
        for budget in (120, 3000, 30000):
            _, cfg, evals = run_sa_from_rl.algo_config(algo, budget, 0, 1.0)
            assert evals[-1] == budget
            assert evals == sorted(evals)
    assert run_sa_from_rl.algo_config("tabu", 3000, 0, 1.0)[2][:3] == [0, 600, 1200]  # start, every 20 x 30
    assert run_sa_from_rl.algo_config("ga", 120, 0, 1.0)[2] == [120]  # 3 generations, only the last entry


def test_budget_must_be_a_multiple_of_120():
    with pytest.raises(SystemExit):
        run_sa_from_rl.parse_args(["--budgets", "100"])


def test_baseline_search_then_all_algorithms(tmp_path):
    search_dir = tmp_path / "search"
    assert run_search.main(["--baseline", "--budgets", "1", "4", "--eval-seeds", "1000", "1001",
                            "--out", str(search_dir / "baseline_c1000")]) == 0
    data = json.loads((search_dir / "baseline_c1000" / "search.json").read_text())
    beam = data["methods"]["cost_beam"]
    assert set(beam) == {"1", "4"} and beam["1"]["legal"] == 1.0
    assert beam["1"]["pf22_fast_cost"] == pytest.approx(beam["1"]["fast_cost"])
    rnd = data["methods"]["random_best_of"]
    assert set(rnd) == {"1000", "1001"} and rnd["1000"]["4"]["fast_cost"] <= rnd["1000"]["1"]["fast_cost"]

    out = tmp_path / "sa"
    rc = run_sa_from_rl.main(["--budget", "4", "--budgets", "120", "--seeds", "0", "--search-dir", str(search_dir),
                              "--allow-missing", "--out", str(out)])
    assert rc == 0
    sa = json.loads((out / "sa.json").read_text())
    assert {r["group"] for r in sa["runs"]} == {"S1_greedy", "S4_random", "S5_cost_beam"}  # RL runs missing
    assert len(sa["runs"]) == (1 + 2 + 1) * 3  # starts x algorithms
    assert set(sa["summary"]) == {"sa", "tabu", "ga"}
    for r in sa["runs"]:
        assert r["final_fast"] <= r["start_fast"] + 1e-9  # all three return the best placement seen
        assert len(r["history"]) == len(r["history_evals"]) and r["history_evals"][-1] == 120
        if r["algo"] != "ga":
            assert r["history"][0] == pytest.approx(r["start_fast"])
        assert r["rules"] == "hard" and r["start_legal"] == 1.0 and r["final_legal"] == 1.0
    assert (out / "sa_runs.csv").is_file()

    soft = tmp_path / "sa_soft"
    assert run_sa_from_rl.main(["--budget", "4", "--budgets", "120", "--seeds", "0", "--algos", "sa",
                                "--search-dir", str(search_dir), "--allow-missing", "--rules", "soft",
                                "--out", str(soft)]) == 0
    runs = json.loads((soft / "sa.json").read_text())["runs"]
    s1 = next(r for r in runs if r["group"] == "S1_greedy")
    assert s1["label"] == "pf22_greedy" and s1["start_legal"] == 0.0  # PF22's own Greedy: closest pair 8.3 um


def test_hard_rules_reject_an_illegal_start(tmp_path):
    base = tmp_path / "baseline_c1000"
    base.mkdir()
    fake = {"success": True, "actions": [0] * 13}  # every macro on cell 0 -> overlaps
    (base / "search.json").write_text(json.dumps(
        {"methods": {"cost_beam": {"4": fake}, "random_best_of": {}}}))
    with pytest.raises(ValueError, match="hard rules"):
        run_sa_from_rl.main(["--budget", "4", "--budgets", "120", "--search-dir", str(tmp_path),
                             "--allow-missing", "--out", str(tmp_path / "o")])


def test_failed_hard_greedy_is_skipped_and_recorded(tmp_path):
    """On 450 um the hard Greedy has no legal start: S1 is left out and the reason kept."""
    args = run_sa_from_rl.parse_args(["--chip", "450", "--search-dir", str(tmp_path), "--allow-missing"])
    problem = run_sa_from_rl.GridProblem(run_sa_from_rl.load_design(450.0))
    skipped = []
    assert run_sa_from_rl.collect_starts(args, problem, skipped) == []
    assert [s["group"] for s in skipped] == ["S1_greedy"] and "Memory_controller" in skipped[0]["reason"]
    with pytest.raises(FileNotFoundError, match="no starts"):  # nothing else to run either
        run_sa_from_rl.main(["--chip", "450", "--budgets", "120", "--search-dir", str(tmp_path),
                             "--allow-missing", "--out", str(tmp_path / "o")])


def test_missing_search_is_an_error_by_default(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_sa_from_rl.main(["--budgets", "120", "--search-dir", str(tmp_path), "--out", str(tmp_path / "o")])


def test_eval_chip_is_only_for_trained_runs():
    with pytest.raises(SystemExit):
        run_search.parse_args(["--baseline", "--eval-chip", "450"])

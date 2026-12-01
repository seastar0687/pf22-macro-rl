"""Tests for run_search.py (baseline mode) and run_sa_from_rl.py on a tiny budget."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_sa_from_rl  # noqa: E402
import run_search  # noqa: E402


def test_steps_to_reach():
    hist = [100.0, 80.0, 60.0, 59.0]
    assert run_sa_from_rl.steps_to_reach(hist, 100.0) == 0
    assert run_sa_from_rl.steps_to_reach(hist, 60.0) == 2 * run_sa_from_rl.HISTORY_EVERY
    assert run_sa_from_rl.steps_to_reach(hist, 10.0) is None


def test_baseline_search_then_sa(tmp_path):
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
    rc = run_sa_from_rl.main(["--budget", "4", "--sa-iters", "40", "--sa-seeds", "0", "--search-dir", str(search_dir),
                              "--allow-missing", "--out", str(out)])
    assert rc == 0
    sa = json.loads((out / "sa.json").read_text())
    groups = {r["group"] for r in sa["runs"]}
    assert groups == {"S1_greedy", "S4_random", "S5_cost_beam"}  # RL runs missing -> skipped
    assert len(sa["runs"]) == 1 + 2 + 1
    for r in sa["runs"]:
        assert r["final_fast"] <= r["start_fast"] + 1e-9  # SA returns the best placement seen
        assert r["history"][0] == pytest.approx(r["start_fast"])
    assert (out / "sa_runs.csv").is_file()


def test_missing_search_is_an_error_by_default(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_sa_from_rl.main(["--sa-iters", "10", "--search-dir", str(tmp_path), "--out", str(tmp_path / "o")])

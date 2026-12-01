"""Tests for the MaskablePPO policy and the shared rollout helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from macro_rl.core import GridProblem, legality_report, load_design  # noqa: E402
from macro_rl.env import EnvConfig  # noqa: E402
from macro_rl.evaluate import masked_softmax, run_episodes, summarize  # noqa: E402
from macro_rl.gym_env import MacroPlacementEnv  # noqa: E402
from macro_rl.ppo import PlacementPolicy, make_score_fn  # noqa: E402

CONFIG = EnvConfig(reward_mode="dense", reward_mu=336.33, reward_sigma=88.84, wire_channel=True)


@pytest.fixture(scope="module")
def problem():
    return GridProblem(load_design(CONFIG.chip_size))


def _model(problem, n_envs=2, **kw):
    venv = DummyVecEnv([lambda: MacroPlacementEnv(CONFIG, problem=problem) for _ in range(n_envs)])
    return MaskablePPO(PlacementPolicy, venv, n_steps=32, batch_size=32, n_epochs=1, gamma=1.0, seed=0, **kw)


def test_policy_structure_and_init(problem):
    model = _model(problem)
    pol = model.policy
    assert isinstance(pol.action_net, torch.nn.Identity)
    assert pol.value_net.in_features == 64
    # cell-head output layer re-initialised with gain 0.01 -> near-uniform initial policy
    assert pol.features_extractor.backbone.cell_head[-1].weight.abs().max() < 0.05
    # one optimizer over every parameter, each exactly once
    opt_params = [p for g in pol.optimizer.param_groups for p in g["params"]]
    assert len(opt_params) == len({id(p) for p in opt_params}) == len(list(pol.parameters()))


def test_logits_are_cell_scores_and_masked(problem):
    model = _model(problem)
    env = MacroPlacementEnv(CONFIG, problem=problem)
    obs, _ = env.reset()
    mask = env.action_masks()
    obs_t, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        dist = model.policy.get_distribution(obs_t, action_masks=mask[None])
        cells, _ = model.policy.features_extractor.backbone(obs_t["grid"], obs_t["vec"])
        value = model.policy.predict_values(obs_t)
    probs = dist.distribution.probs[0].numpy()
    assert value.shape == (1, 1)
    assert np.all(probs[~mask] == 0) and probs[mask].sum() == pytest.approx(1.0, abs=1e-5)
    # the policy's probabilities are softmax(cell scores) over legal cells
    expected = masked_softmax(cells[0].numpy(), mask, 1.0)
    assert np.allclose(probs, expected, atol=1e-5)


def test_short_training_runs_and_stays_legal(problem):
    model = _model(problem)
    model.learn(total_timesteps=128)
    assert model.num_timesteps >= 128
    recs = run_episodes(CONFIG, problem, make_score_fn(model), 8, "sample", 1.0, np.random.default_rng(0))
    s = summarize(recs)
    assert s["episodes"] == 8 and s["success_rate"] > 0  # random-level policy succeeds ~always at 1000
    for r in recs:
        assert len(r["actions"]) <= problem.num_macros
        if r["success"]:
            placed = {k: problem.anchor(a) for k, a in enumerate(r["actions"])}  # keyed by macro index
            rep = legality_report(problem.design, problem.to_placement(placed))
            assert rep["legal"] == 1.0, rep
            assert problem.partial_fast_cost(placed) == pytest.approx(r["fast_cost"])


def test_greedy_is_deterministic_and_matches_score_argmax(problem):
    rng = np.random.default_rng(0)
    table = rng.normal(size=problem.n * problem.n)

    def score_fn(grid, vec):
        return np.tile(table, (grid.shape[0], 1))

    a = run_episodes(CONFIG, problem, score_fn, 2, "greedy")
    assert a[0]["actions"] == a[1]["actions"]
    # first action = best legal cell under the fixed table
    from macro_rl.env import MacroPlacementCore

    core = MacroPlacementCore(CONFIG, problem=problem)
    core.reset()
    m = core.action_masks()
    assert a[0]["actions"][0] == int(np.argmax(np.where(m, table, -np.inf)))


def test_masked_softmax():
    p = masked_softmax(np.array([1.0, 2.0, 3.0]), np.array([True, False, True]), 1.0)
    assert p[1] == 0 and p.sum() == pytest.approx(1.0)
    assert p[2] / p[0] == pytest.approx(np.e**2)
    with pytest.raises(ValueError):
        masked_softmax(np.zeros(3), np.ones(3, bool), 0.0)


def test_train_ppo_cli_smoke(tmp_path, monkeypatch):
    import train_ppo
    from macro_rl import runutil

    monkeypatch.setattr(runutil, "RESULTS_DIR", tmp_path)
    rc = train_ppo.main(
        ["--steps", "200", "--n-envs", "2", "--eval-every", "128", "--eval-samples", "2", "--final-samples", "2", "--exp", "t"]
    )
    assert rc == 0
    out = tmp_path / "t" / "ppo_c1000_h1_s0"
    for name in ("config.json", "progress.csv", "model.pt", "eval.json"):
        assert (out / name).is_file(), name
    rows = (out / "progress.csv").read_text().strip().splitlines()
    assert rows[0].startswith("env_steps,")
    # --steps 200 is rounded up to one whole rollout (2 x 128 = 256), same as train_dqn
    assert [r.split(",")[0] for r in rows[1:]] == ["0", "128", "256"]
    with pytest.raises(FileExistsError):
        train_ppo.main(["--steps", "64", "--n-envs", "2", "--exp", "t"])

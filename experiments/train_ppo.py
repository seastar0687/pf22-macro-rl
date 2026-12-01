"""Train MaskablePPO on the grid macro-placement MDP (research plan, section 4).

    python experiments/train_ppo.py --chip 1000 --hint 1 --seed 0 --steps 500000

Writes experiments/results/<exp>/ppo_c<chip>_h<hint>_s<seed>/
    config.json   every setting, seeds, device, package versions, git commit
    progress.csv  E1: one row every --eval-every env steps (plus one before training)
    model.pt      final policy state_dict
    eval.json     E2: final deterministic placement + sampled summary
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.utils import set_random_seed  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from macro_rl.core import PROJECT_ROOT, GridProblem, load_design  # noqa: E402
from macro_rl.env import EnvConfig, load_reward_norm  # noqa: E402
from macro_rl.evaluate import evaluate_policy, run_episodes, summarize  # noqa: E402
from macro_rl.gym_env import MacroPlacementEnv  # noqa: E402
from macro_rl.ppo import PlacementPolicy, make_score_fn  # noqa: E402
from macro_rl.runutil import (  # noqa: E402
    PPO_N_STEPS,
    SUMMARY_JSON,
    rounded_steps,
    ProgressLog,
    environment_info,
    mean_or_nan,
    prepare_run_dir,
    run_id,
    write_json,
)

PPO_DEFAULTS = dict(
    n_steps=PPO_N_STEPS,
    batch_size=256,
    n_epochs=4,
    learning_rate=3e-4,
    gamma=1.0,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    normalize_advantage=True,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chip", type=float, default=1000.0, choices=[1000.0, 450.0])
    p.add_argument("--hint", type=int, default=1, choices=[0, 1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=500_000, help="total environment steps")
    p.add_argument("--exp", default="ppo", help="experiment folder under experiments/results")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--lr", type=float, default=PPO_DEFAULTS["learning_rate"])
    p.add_argument("--min-spacing", type=float, default=10.0)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-samples", type=int, default=32)
    p.add_argument("--final-samples", type=int, default=64)
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--threads", type=int, default=4, help="torch.set_num_threads")
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if args.steps <= 0 or args.eval_every <= 0 or args.n_envs <= 0:
        p.error("--steps, --eval-every and --n-envs must be positive")
    return args


class E1Callback(BaseCallback):
    """Evaluate every ``every`` env steps; the first row is written before training."""

    def __init__(self, every, evaluate, log: ProgressLog, t_start: float) -> None:
        super().__init__()
        self.every = every
        self.evaluate = evaluate
        self.log = log
        self.t_start = t_start
        self.next_eval = every
        self.episodes = 0
        self.last_logged = -1
        self.eval_seconds = 0.0

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes += 1
        if self.num_timesteps >= self.next_eval:
            self.write_row()
            while self.next_eval <= self.num_timesteps:
                self.next_eval += self.every
        return True

    def write_row(self) -> None:
        buf = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
        row = {
            "env_steps": self.num_timesteps,
            "wall_seconds": round(time.perf_counter() - self.t_start, 2),
            "train_episodes": self.episodes,
            "train_success_rate_window": mean_or_nan(float(e.get("success", 0)) for e in buf),
            "train_return_window": mean_or_nan(e["r"] for e in buf),
        }
        row.update(self.evaluate())
        self.eval_seconds += row["eval_seconds"]
        self.log.append(row)
        self.last_logged = self.num_timesteps
        if self.verbose:
            print(row, flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    set_random_seed(args.seed)
    total_steps = rounded_steps(args.steps, args.n_envs)

    mu, sigma = load_reward_norm(SUMMARY_JSON, args.chip)
    config = EnvConfig(
        chip_size=args.chip,
        reward_mode="dense",
        reward_mu=mu,
        reward_sigma=sigma,
        wire_channel=bool(args.hint),
        min_spacing=args.min_spacing,
    )
    problem = GridProblem(load_design(args.chip), n=config.grid, min_spacing=config.min_spacing)

    rid = run_id("ppo", args.chip, args.hint, args.seed)
    out = prepare_run_dir(args.exp, rid, args.overwrite)

    def make_env():
        return Monitor(MacroPlacementEnv(config, problem=problem), info_keywords=("success",))

    venv = DummyVecEnv([make_env for _ in range(args.n_envs)])
    venv.seed(args.seed)

    ppo_kwargs = dict(PPO_DEFAULTS, learning_rate=args.lr)
    model = MaskablePPO(
        PlacementPolicy,
        venv,
        policy_kwargs=dict(features_extractor_kwargs=dict(width=args.width)),
        seed=args.seed,
        device=args.device,
        verbose=0,
        **ppo_kwargs,
    )
    n_params = sum(p.numel() for p in model.policy.parameters())

    write_json(
        out / "config.json",
        {
            "algo": "ppo",
            "run_id": rid,
            "args": vars(args),
            "total_env_steps": total_steps,
            "env": asdict(config),
            "ppo": ppo_kwargs,
            "network": {"width": args.width, "num_blocks": 4, "pool_after": [2, 4], "params": n_params},
            "reward_norm_source": str(SUMMARY_JSON.relative_to(PROJECT_ROOT)),
            "environment": environment_info(),
        },
    )

    score_fn = make_score_fn(model, device=args.device)
    eval_rng = np.random.default_rng(args.eval_seed)

    def evaluate():
        return evaluate_policy(config, problem, score_fn, args.eval_samples, 1.0, eval_rng)

    log = ProgressLog(out / "progress.csv")
    t0 = time.perf_counter()
    callback = E1Callback(args.eval_every, evaluate, log, t0)
    callback.verbose = 1
    callback.init_callback(model)
    callback.write_row()  # step 0
    model.learn(total_timesteps=total_steps, callback=callback, progress_bar=False)
    train_seconds = time.perf_counter() - t0
    assert model.num_timesteps == total_steps, (model.num_timesteps, total_steps)
    if callback.last_logged != model.num_timesteps:
        callback.write_row()  # final row if the last step was not an eval point

    torch.save(model.policy.state_dict(), out / "model.pt")

    det = run_episodes(config, problem, score_fn, 1, mode="greedy")[0]
    final_rng = np.random.default_rng(args.eval_seed)
    sampled = run_episodes(config, problem, score_fn, args.final_samples, "sample", 1.0, final_rng)
    write_json(
        out / "eval.json",
        {
            "env_steps": model.num_timesteps,
            "train_seconds": train_seconds,  # includes the E1 evaluations
            "eval_seconds": callback.eval_seconds,
            "steps_per_second": model.num_timesteps / (train_seconds - callback.eval_seconds),
            "train_episodes": callback.episodes,
            "deterministic": det,
            "sampled": summarize(sampled),
            "sampled_best_actions": min(
                (r for r in sampled if r["success"]), key=lambda r: r["fast_cost"], default=None
            ),
        },
    )
    print(f"done: {out}  steps/s={model.num_timesteps / (train_seconds - callback.eval_seconds):.0f}  det={det['fast_cost']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Train masked Double + Dueling DQN on the grid macro-placement MDP (research plan, section 5).

    python experiments/train_dqn.py --chip 1000 --hint 1 --seed 0 --steps 500000

Same outputs as train_ppo.py: experiments/results/<exp>/dqn_c<chip>_h<hint>_s<seed>/
{config.json, progress.csv, model.pt, eval.json}. Sampled evaluations use Boltzmann
sampling exp(Q / tau) over legal cells.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from macro_rl.core import PROJECT_ROOT, GridProblem, load_design  # noqa: E402
from macro_rl.dqn import DQNAgent, DQNConfig, linear_epsilon  # noqa: E402
from macro_rl.env import EnvConfig, MacroPlacementCore, load_reward_norm  # noqa: E402
from macro_rl.evaluate import evaluate_policy, run_episodes, summarize  # noqa: E402
from stable_baselines3.common.utils import set_random_seed  # noqa: E402

from macro_rl.runutil import (  # noqa: E402
    SUMMARY_JSON,
    rounded_steps,
    ProgressLog,
    environment_info,
    mean_or_nan,
    prepare_run_dir,
    run_id,
    write_json,
)


def parse_args(argv=None):
    d = DQNConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chip", type=float, default=1000.0, choices=[1000.0, 450.0])
    p.add_argument("--hint", type=int, default=1, choices=[0, 1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=500_000, help="total environment steps (transitions)")
    p.add_argument("--exp", default="dqn")
    p.add_argument("--n-envs", type=int, default=d.n_envs)
    p.add_argument("--width", type=int, default=d.width)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--buffer-size", type=int, default=d.buffer_size)
    p.add_argument("--learning-starts", type=int, default=d.learning_starts)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--target-sync", type=int, default=d.target_sync)
    p.add_argument("--tau", type=float, default=0.05, help="Boltzmann temperature for sampled evaluation")
    p.add_argument("--min-spacing", type=float, default=10.0)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-samples", type=int, default=32)
    p.add_argument("--final-samples", type=int, default=64)
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if min(args.steps, args.eval_every, args.n_envs, args.batch_size) <= 0 or args.tau <= 0:
        p.error("--steps, --eval-every, --n-envs, --batch-size and --tau must be positive")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    set_random_seed(args.seed)  # random, np.random, torch (same as train_ppo.py)
    rng = np.random.default_rng(args.seed)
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
    envs = [MacroPlacementCore(config, problem=problem) for _ in range(args.n_envs)]
    e0 = envs[0]
    grid_shape = (e0.num_channels, e0.n, e0.n)
    mask_channel = e0.M  # channel M of the grid is the legal mask (env._obs)

    cfg = DQNConfig(
        n_envs=args.n_envs,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        lr=args.lr,
        target_sync=args.target_sync,
        width=args.width,
    )
    agent = DQNAgent(grid_shape, e0.vec_dim, mask_channel, cfg, device=args.device)

    rid = run_id("dqn", args.chip, args.hint, args.seed)
    out = prepare_run_dir(args.exp, rid, args.overwrite)
    write_json(
        out / "config.json",
        {
            "algo": "dqn",
            "run_id": rid,
            "args": vars(args),
            "total_env_steps": total_steps,
            "env": asdict(config),
            "dqn": asdict(cfg),
            "network": {
                "width": args.width,
                "num_blocks": 4,
                "pool_after": [2, 4],
                "params": sum(p.numel() for p in agent.q.parameters()),
            },
            "reward_norm_source": str(SUMMARY_JSON.relative_to(PROJECT_ROOT)),
            "environment": environment_info(),
        },
    )

    eval_rng = np.random.default_rng(args.eval_seed)
    log = ProgressLog(out / "progress.csv")
    t0 = time.perf_counter()
    window = deque(maxlen=100)  # (return, success) of recent training episodes
    stats = {"episodes": 0, "loss": deque(maxlen=200), "q_mean": deque(maxlen=200), "eval_seconds": 0.0}
    env_steps = 0

    def write_row(eps: float) -> None:
        row = {
            "env_steps": env_steps,
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "train_episodes": stats["episodes"],
            "train_success_rate_window": mean_or_nan(s for _, s in window),
            "train_return_window": mean_or_nan(r for r, _ in window),
            "epsilon": eps,
            "updates": agent.updates,
            "loss": mean_or_nan(stats["loss"]),
            "q_mean": mean_or_nan(stats["q_mean"]),
        }
        row.update(evaluate_policy(config, problem, agent.score_fn, args.eval_samples, args.tau, eval_rng))
        stats["eval_seconds"] += row["eval_seconds"]
        log.append(row)
        print(row, flush=True)

    obs = [e.reset()[0] for e in envs]
    ep_return = np.zeros(args.n_envs)
    write_row(cfg.eps_start)
    next_eval = args.eval_every
    last_logged = 0
    eps = cfg.eps_start
    while env_steps < total_steps:
        eps = linear_epsilon(env_steps, total_steps, cfg)
        grid = np.stack([o["grid"] for o in obs])
        vec = np.stack([o["vec"] for o in obs])
        masks = np.stack([e.action_masks() for e in envs])
        actions = agent.act(grid, vec, masks, eps, rng)
        rewards = np.zeros(args.n_envs, dtype=np.float32)
        dones = np.zeros(args.n_envs, dtype=np.float32)
        for i, e in enumerate(envs):
            obs[i], r, term, _, info = e.step(int(actions[i]))
            rewards[i], dones[i] = r, float(term)
            ep_return[i] += r
            if term:
                window.append((ep_return[i], float(info["success"])))
                stats["episodes"] += 1
                ep_return[i] = 0.0
                obs[i] = e.reset()[0]
        agent.buffer.add(grid, vec, actions, rewards, dones)
        env_steps += args.n_envs
        if agent.buffer.num_transitions >= cfg.learning_starts and (env_steps // args.n_envs) % cfg.train_every == 0:
            info = agent.update(rng)
            stats["loss"].append(info["loss"])
            stats["q_mean"].append(info["q_mean"])
        if env_steps >= next_eval:
            write_row(eps)
            last_logged = env_steps
            while next_eval <= env_steps:
                next_eval += args.eval_every
    train_seconds = time.perf_counter() - t0
    if last_logged != env_steps:
        write_row(eps)

    torch.save(agent.state_dict(), out / "model.pt")
    det = run_episodes(config, problem, agent.score_fn, 1, mode="greedy")[0]
    sampled = run_episodes(
        config, problem, agent.score_fn, args.final_samples, "sample", args.tau, np.random.default_rng(args.eval_seed)
    )
    write_json(
        out / "eval.json",
        {
            "env_steps": env_steps,
            "train_seconds": train_seconds,  # includes the E1 evaluations
            "eval_seconds": stats["eval_seconds"],
            "steps_per_second": env_steps / (train_seconds - stats["eval_seconds"]),
            "train_episodes": stats["episodes"],
            "updates": agent.updates,
            "tau": args.tau,
            "deterministic": det,
            "sampled": summarize(sampled),
            "sampled_best_actions": min(
                (r for r in sampled if r["success"]), key=lambda r: r["fast_cost"], default=None
            ),
        },
    )
    print(f"done: {out}  steps/s={env_steps / (train_seconds - stats['eval_seconds']):.0f}  det={det['fast_cost']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

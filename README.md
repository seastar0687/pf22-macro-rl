# PF22 macro placement: baseline check and RL environment

This repo extends the PF22 macro-placement pipeline
([SpeedTomy/PF22_GNN_CPU](https://github.com/SpeedTomy/PF22_GNN_CPU)) toward a
reinforcement-learning approach for the Deep RL final project.

The original pipeline is included **unchanged** as a git submodule pinned to
commit `f35bdb4`. Everything new lives in `experiments/` and only imports the
original code (design loader, cost function, Greedy, SA).

**Results so far: see [REPORT.md](REPORT.md).**
**Research plan (draft): [English](docs/research_plan_en.md) · [中文](docs/research_plan_zh.md).**

## Setup

```bash
git clone --recursive https://github.com/seastar0687/pf22-macro-rl.git
cd pf22-macro-rl
python3 -m venv .venv && source .venv/bin/activate   # or: uv venv .venv
pip install -r requirements.txt
```

If you cloned without `--recursive`, run `git submodule update --init`.
To use another checkout of the PF22 code, set `PF22_DIR` to its
`code_python_macro/macro_placement_project` folder.

## Reproduce

```bash
python -m pytest experiments/tests -q          # 27 tests, a few seconds
python experiments/baseline_check.py | tee experiments/results/baseline_check/log.txt   # about 45 s
```

`baseline_check.py` writes `runs.csv` (one row per run) and `summary.json`
(aggregates plus the reward normalisation constants) to
`experiments/results/baseline_check/`; `log.txt` is its console output. All randomness is seeded; a rerun gives
the same numbers apart from timings.

## Layout

| Path | What it is |
|---|---|
| `experiments/macro_rl/core.py` | Grid version of the problem: fixed macro order, legal-cell mask, incremental fast cost, wrappers around the original cost function |
| `experiments/macro_rl/env.py` | Sequential placement environment (numpy only), reward modes, observation |
| `experiments/macro_rl/gym_env.py` | Gymnasium wrapper; exposes `action_masks()` for MaskablePPO |
| `experiments/baseline_check.py` | Greedy, random grid placement and SA on two chip sizes |
| `experiments/tests/` | Checks the mask against brute force, the incremental cost against the original cost, rewards, observations |
| `experiments/results/baseline_check/` | Output of the run reported in REPORT.md |
| `third_party/PF22_GNN_CPU/` | Original pipeline (submodule, read-only) |

## The RL formulation in one paragraph

An episode places the 13 macros one by one, largest area first. The chip is a
20 × 20 grid; an action is the cell for the current macro's lower-left corner
(400 actions). Cells that would leave the chip, overlap a placed macro or come
closer than 10 µm to one are masked out. The reward is the original **fast
cost** (HPWL + timing + preferred zone), normalised by the mean `mu` and std
`sigma` of random placements: `(mu - cost) / sigma` at the end of a
successful episode, or the same total split per step (`-Δcost / sigma`).
If a macro has no legal cell left, the episode ends with a fixed return of −10.
A masked Double + Dueling DQN (main method, plus Q-value beam search) and
MaskablePPO (reference) are planned; the full design is in the research plan.

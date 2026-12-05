# PF22 macro placement: baseline check and RL environment

This repo extends the PF22 macro-placement pipeline
([SpeedTomy/PF22_GNN_CPU](https://github.com/SpeedTomy/PF22_GNN_CPU)) toward a
reinforcement-learning approach for the Deep RL final project.

The original pipeline is included **unchanged** as a git submodule pinned to
commit `8ff35f4`. Everything new lives in `experiments/` and only imports the
original code (design loader, cost function, Greedy, SA). Up to `f35bdb4`, PF22's Greedy
scaled the preferred-zone centre by the chip size twice; every Greedy result here is from
`8ff35f4`, which fixes it. On the 450 µm chip the fixed Greedy finds no legal spot for
Memory_controller under the 10 µm rule, so that chip has no Greedy start.

**Experiment report (中文, all results and figures): download and open
[docs/PF22_RL_experiment_report.html](docs/PF22_RL_experiment_report.html) in a browser**
(GitHub shows only its source). Baseline check: [REPORT.md](REPORT.md).
**Research plan: [English](docs/research_plan_en.md) · [中文](docs/research_plan_zh.md).**

## Results in brief

Fast cost on the 1000 µm chip, lower is better, mean of 3 training seeds. Every RL
placement and every optimizer result below obeys the 10 µm spacing rule.

| Question | Result |
|---|---|
| RQ1: does RL learn? | One placement, no search: DQN **51.5**, PPO **47.7**. Grid Greedy 67.7, random 336.3. |
| RQ2: Q-value beam search | DQN Q beam, B = 1,024: **46.8**. No-learning cost beam 56.2, DQN Boltzmann best-of-1,024 56.3, PPO log-prob beam 46.4. |
| RQ3: RL as the start for SA / Tabu / GA | DQN start + Tabu, 30k evaluations: **39.5**, the best of all. With 3k evaluations: 40.6, about the same as Greedy + SA with 30k (41.1). The best result depends on the DQN training seed (37.5 / 41.6 / 39.4). |
| Same-grid control: SA on the RL's 20 × 20 grid | Best 44.5 with 30k evaluations (RL beam: 46.4–46.8 with 1,024). With 3k: 54.7. The grid costs SA about 3–4 points (continuous SA: 41.1). |
| RQ5: 450 µm chip | Trained on 450: PPO log-prob beam **104.4** (cost beam 112.8). The 1000 µm model used as is (zero-shot): 173.6, so a new chip size needs retraining. |

Figures and tables: `experiments/results/figures/`.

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
python -m pytest experiments/tests -q          # 85 tests
python experiments/baseline_check.py | tee experiments/results/baseline_check/log.txt   # about 45 s
bash experiments/run_main.sh                    # 12 trainings on the 1000 um chip (about 25-65 min each)
bash experiments/run_r5.sh                      # 6 trainings on the 450 um chip
bash experiments/run_post.sh                    # beam search / best-of-K, then SA, Tabu and GA from each start
bash experiments/run_post_450.sh                # the same on 450 um, plus zero-shot from the 1000 um models
python experiments/run_grid_sa.py --chip 1000   # SA on the RL grid, same starts (and --chip 450)
python experiments/make_figures.py              # figures and tables -> experiments/results/figures/
python experiments/build_report.py              # single-file report -> docs/PF22_RL_experiment_report.html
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
| `experiments/train_dqn.py`, `train_ppo.py` | Masked Double + Dueling DQN and MaskablePPO training |
| `experiments/run_search.py` | Q beam, log-prob beam, best-of-K and the no-learning controls |
| `experiments/run_sa_from_rl.py`, `macro_rl/hard_rules.py` | PF22's SA, Tabu and GA from each start, with the hard 10 µm rule |
| `experiments/run_grid_sa.py`, `macro_rl/grid_sa.py` | PF22's SA moved onto the RL grid (same-resolution control) |
| `experiments/make_figures.py`, `build_report.py` | Figures, tables and the single-file report |
| `experiments/results/report.html` | Report source (figures linked from `results/figures/`) |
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
MaskablePPO (reference) are trained on it; the full design is in the research
plan and the experiment report.

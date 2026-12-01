# Baseline check (2026-12-01)

**Goal.** Before building the RL agents, measure what the existing methods
achieve on the 13-macro CPU, check which cost terms actually drive the
numbers, and get the constants the RL reward needs.

**Everything here reuses the original PF22 code unchanged** (loader, cost
function, Greedy, SA at commit `f35bdb4`). To reproduce, see the README.

## Setup

| | 1000 × 1000 | 450 × 450 |
|---|---|---|
| Why | PF22 default | Denser chip, so placement can actually fail |
| Utilisation (macro area / chip area) | 10.2 % | 50.3 % |
| Grid cell (20 × 20 grid) | 50 µm | 22.5 µm |

Methods:

- **Greedy**: the original zone method.
- **Random**: 1,000 episodes of random *legal* grid placement, the same rules
  the RL agent will face (mask: inside the chip, no overlap, spacing ≥ 10 µm).
- **SA**: the original simulated annealing, started from Greedy, 30,000
  iterations (PF22's budget), 3 seeds, optimising the **fast cost** (its
  default). On 450 we also ran a variant with the move size scaled by 0.45
  to match the smaller chip.

Two cost views, both from the original `CostFunction`. Lower is better.

- **Fast cost**: HPWL + 4 × timing + 150 × preferred zone.
- **Full cost**: fast cost + 800 × congestion + 500 × thermal.

Both include the hard-constraint penalties.

## Results

### 1000 × 1000

| Method | Fast cost | Full cost | Congestion share of full cost | No overlap | Spacing ≥ 10 µm |
|---|---:|---:|---:|:-:|:-:|
| Greedy | 132.6 | 34,949 | 91 % | yes | **no** (4 pairs, closest 5.8 µm) |
| Random, mean of 1,000 | 336.3 (std 88.8) | 9,392 | 75 % | yes | yes |
| Random, best of 1,000 | 165.3 | 4,502 | | | |
| SA, mean of 3 seeds | 42.0 | 48,333 | 91 % | yes | **no** (closest 9.2 µm) |

### 450 × 450

| Method | Fast cost | Full cost | Congestion share of full cost | Spacing ≥ 10 µm |
|---|---:|---:|---:|:-:|
| Greedy | 232.8 | 8,448 | 89 % | **no** (1 pair, 7.5 µm) |
| Random, mean over successes | 342.5 (std 74.2) | 6,858 | 83 % | yes |
| SA, original move size | 88.2 | 19,106 | 94 % | **no** |
| SA, move size × 0.45 | 84.8 | 17,120 | 94 % | **no** |

On 450, random placement completes only **56.7 %** of episodes. Failed
episodes get stuck at macro 6 to 12 of 13 (median 11).

The fast and full costs are normalised by chip size, so numbers from the two
chips are not directly comparable.

Raw data: [`runs.csv`](experiments/results/baseline_check/runs.csv),
[`summary.json`](experiments/results/baseline_check/summary.json),
[`log.txt`](experiments/results/baseline_check/log.txt).

## Findings

1. **Congestion dominates the full cost.** It is 75–94 % of the full cost for
   every method. HPWL, timing and zone together are only a few percent.
2. **Fast cost and full cost disagree.** SA is by far the best on fast cost,
   but the worst on full cost. Random placement has the best full cost
   simply because it spreads the macros out. Pulling macros together for
   wirelength is exactly what the congestion term punishes.
3. **Greedy and every SA run break the 10 µm spacing rule.** None of them
   overlap. The cause is the penalty's scale: `spacing_cost` adds
   `((10 − d) / chip_side)²` per pair, times weight 30,000. So even two
   touching macros cost at most 3.0 on the 1000 chip (14.8 on 450). SA gains
   more than that from shorter wires, so it accepts the violation.
4. **The 450 chip makes the problem harder in a useful way.** Random
   placement fails 43 % of the time, mostly near the end. An agent has to
   learn to leave room for the last macros, which the 1000 chip never
   requires.
5. **Evaluation is cheap.** Fast cost takes about 0.1 ms and full cost about
   0.5 ms. A full random episode takes about 1 ms. RL training time will be
   spent in the neural network, not the simulator.
6. **There is a clear target for RL.** On the 1000 chip, the best of 1,000
   random placements reaches 165, while SA reaches about 42. Whether a policy
   on a 50 µm grid can get near 42 is the open question.

**Reward constants** (fast cost of successful random placements). These are
stored in `summary.json` and read by the environment.

| Chip | mu | sigma |
|---|---:|---:|
| 1000 | 336.3 | 88.8 |
| 450 | 342.5 | 74.2 |

## Not done yet

- GA and Tabu were not rerun. Their numbers exist in the original
  `ga_sa_tabu_report.json`.
- SA has only 3 seeds per setting.
- Nobody has measured how much the 20 × 20 grid itself costs compared with
  continuous positions. One way would be to snap SA results to the grid and
  re-score them.

## Questions for the group

1. **Spacing rule.** The RL mask enforces 10 µm strictly, but Greedy and SA
   violate it. Which should we do?
   - (a) Keep RL strict and report the baseline violations.
   - (b) Relax the RL mask to "no overlap, inside the chip" only, matching
     what PF22 effectively accepted.
   - (c) Add a legalisation pass that pushes baseline macros apart to 10 µm
     before scoring.

   My suggestion is (a) as the main result, with (b) as a side run.
2. **Chip size.** Should RL target the PF22 default (1000, 10 % utilisation),
   the denser 450 chip, or both?
3. **Objective.** Are we fine optimising the fast cost and only *reporting*
   the full cost? Given finding 2, optimising the full cost as it stands
   mostly means spreading macros apart.
4. **Baselines and budget.** Which baselines go in the final comparison:
   Greedy, SA, random, plus GA and Tabu? Should we compare at an equal number
   of cost evaluations?
5. **Grid and order.** Is a 20 × 20 grid with "largest macro first" placement
   order acceptable for the first version?

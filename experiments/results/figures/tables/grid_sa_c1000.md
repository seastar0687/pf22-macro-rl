| start | start cost | grid SA 3k | grid SA 30k | continuous SA 3k | continuous SA 30k | grid SA legal runs |
|---|---|---|---|---|---|---|
| Grid Greedy (cost beam B=1) | 67.7 | 54.7 ± 2.2 | 44.5 ± 0.7 | — | — | 6/6 |
| Greedy (hard 10 µm) | 143.8 | — | — | 67.5 ± 2.1 | 40.7 ± 0.4 | — |
| DQN Q beam (B=64) | 48.3 | 47.6 ± 1.6 | 47.2 ± 1.7 | 47.6 ± 1.8 | 43.1 ± 3.0 | 18/18 |
| PPO sampling (K=64) | 47.2 | 47.2 ± 3.2 | 44.9 ± 0.8 | 45.7 ± 2.2 | 42.4 ± 1.6 | 18/18 |
| Cost beam (B=64, no learning) | 59.3 | 49.5 ± 1.6 | 47.3 ± 1.7 | 53.0 ± 4.7 | 42.7 ± 2.4 | 6/6 |
| Random best-of-64 | 191.9 | 51.6 ± 2.8 | 46.4 ± 1.4 | 52.8 ± 4.7 | 42.3 ± 1.9 | 18/18 |

1000 µm chip, hard 10 µm rule, fast cost, mean ± std over SA seeds 0-2 (and the 3 RL / random starts). Grid SA keeps every corner on the RL's 20 x 20 grid; continuous SA is PF22's. The Greedy rows are different starts: grid SA cannot start from PF22's off-grid Greedy.

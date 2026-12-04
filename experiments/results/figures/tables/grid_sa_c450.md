| start | start cost | grid SA 3k | grid SA 30k | continuous SA 3k | continuous SA 30k | grid SA legal runs |
|---|---|---|---|---|---|---|
| Grid Greedy (cost beam B=1) | 235.9 | 187.6 ± 41.0 | 107.4 ± 5.9 | — | — | 6/6 |
| Greedy (hard 10 µm) | 323.5 | — | — | 128.7 ± 17.3 | 89.3 ± 5.8 | — |
| DQN Q beam (B=64) | 111.7 | 104.5 ± 8.5 | 106.1 ± 7.1 | 99.0 ± 6.3 | 93.2 ± 6.2 | 18/18 |
| PPO sampling (K=64) | 109.3 | 104.9 ± 3.1 | 97.8 ± 3.8 | 98.0 ± 4.5 | 87.7 ± 3.3 | 18/18 |
| Cost beam (B=64, no learning) | 144.4 | 129.1 ± 1.7 | 99.4 ± 2.0 | 118.4 ± 10.5 | 84.2 ± 2.5 | 6/6 |
| Random best-of-64 | 236.1 | 139.4 ± 15.9 | 111.0 ± 14.5 | 126.7 ± 14.8 | 98.3 ± 9.8 | 18/18 |

450 µm chip, hard 10 µm rule, fast cost, mean ± std over SA seeds 0-2 (and the 3 RL / random starts). Grid SA keeps every corner on the RL's 20 x 20 grid; continuous SA is PF22's. The Greedy rows are different starts: grid SA cannot start from PF22's off-grid Greedy.

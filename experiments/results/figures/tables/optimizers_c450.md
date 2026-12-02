| algorithm | start | start cost | 3k evals (mean ± std) | 30k evals (mean ± std) | runs per budget | legal final placements (3k + 30k runs) |
|---|---|---|---|---|---|---|
| SA | Greedy (hard 10 µm) | 323.5 | 128.7 ± 17.3 | 89.3 ± 5.8 | 3 | 6/6 |
| SA | DQN Q beam (B=64) | 111.7 | 99.0 ± 6.3 | 93.2 ± 6.2 | 9 | 18/18 |
| SA | PPO sampling (K=64) | 109.3 | 98.0 ± 4.5 | 87.7 ± 3.3 | 9 | 18/18 |
| SA | Cost beam (B=64, no learning) | 144.4 | 118.4 ± 10.5 | 84.2 ± 2.5 | 3 | 6/6 |
| SA | Random best-of-64 | 236.1 | 126.7 ± 14.8 | 98.3 ± 9.8 | 9 | 18/18 |
| Tabu search | Greedy (hard 10 µm) | 323.5 | 165.6 ± 26.3 | 149.7 ± 23.9 | 3 | 6/6 |
| Tabu search | DQN Q beam (B=64) | 111.7 | 96.5 ± 6.2 | 98.4 ± 5.9 | 9 | 18/18 |
| Tabu search | PPO sampling (K=64) | 109.3 | 93.5 ± 1.9 | 92.8 ± 2.7 | 9 | 18/18 |
| Tabu search | Cost beam (B=64, no learning) | 144.4 | 118.2 ± 3.5 | 115.1 ± 4.8 | 3 | 6/6 |
| Tabu search | Random best-of-64 | 236.1 | 139.9 ± 8.5 | 125.0 ± 17.4 | 9 | 18/18 |
| GA | Greedy (hard 10 µm) | 323.5 | 317.1 ± 8.5 | 244.8 ± 17.6 | 3 | 6/6 |
| GA | DQN Q beam (B=64) | 111.7 | 111.1 ± 6.3 | 106.3 ± 5.7 | 9 | 18/18 |
| GA | PPO sampling (K=64) | 109.3 | 109.3 ± 3.6 | 102.1 ± 1.8 | 9 | 18/18 |
| GA | Cost beam (B=64, no learning) | 144.4 | 144.2 ± 0.3 | 131.5 ± 5.2 | 3 | 6/6 |
| GA | Random best-of-64 | 236.1 | 231.4 ± 11.6 | 180.1 ± 14.9 | 9 | 18/18 |

450 µm chip, hard 10 µm rule, wire hint on, fast cost (E5).

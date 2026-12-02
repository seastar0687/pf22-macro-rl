| algorithm | start | start cost | 3k evals (mean ± std) | 30k evals (mean ± std) | runs per budget | legal final placements (3k + 30k runs) |
|---|---|---|---|---|---|---|
| SA | Greedy (hard 10 µm) | 143.8 | 67.5 ± 2.1 | 40.7 ± 0.4 | 3 | 6/6 |
| SA | DQN Q beam (B=64) | 48.3 | 47.6 ± 1.8 | 43.1 ± 3.0 | 9 | 18/18 |
| SA | PPO sampling (K=64) | 47.2 | 45.7 ± 2.2 | 42.4 ± 1.6 | 9 | 18/18 |
| SA | Cost beam (B=64, no learning) | 59.3 | 53.0 ± 4.7 | 42.7 ± 2.4 | 3 | 6/6 |
| SA | Random best-of-64 | 191.9 | 52.8 ± 4.7 | 42.3 ± 1.9 | 9 | 18/18 |
| Tabu search | Greedy (hard 10 µm) | 143.8 | 101.3 ± 2.0 | 71.0 ± 3.3 | 3 | 6/6 |
| Tabu search | DQN Q beam (B=64) | 48.3 | 40.6 ± 0.8 | 39.5 ± 2.0 | 9 | 18/18 |
| Tabu search | PPO sampling (K=64) | 47.2 | 40.6 ± 1.5 | 40.3 ± 1.5 | 9 | 18/18 |
| Tabu search | Cost beam (B=64, no learning) | 59.3 | 50.8 ± 0.2 | 45.7 ± 0.2 | 3 | 6/6 |
| Tabu search | Random best-of-64 | 191.9 | 73.4 ± 10.2 | 45.3 ± 4.6 | 9 | 18/18 |
| GA | Greedy (hard 10 µm) | 143.8 | 142.0 ± 1.6 | 101.1 ± 8.9 | 3 | 6/6 |
| GA | DQN Q beam (B=64) | 48.3 | 48.1 ± 1.5 | 45.0 ± 0.8 | 9 | 18/18 |
| GA | PPO sampling (K=64) | 47.2 | 46.7 ± 2.8 | 44.2 ± 1.9 | 9 | 18/18 |
| GA | Cost beam (B=64, no learning) | 59.3 | 58.9 ± 0.6 | 56.4 ± 0.3 | 3 | 6/6 |
| GA | Random best-of-64 | 191.9 | 93.1 ± 15.0 | 63.0 ± 11.0 | 9 | 18/18 |

1000 µm chip, hard 10 µm rule, wire hint on, fast cost (E5).

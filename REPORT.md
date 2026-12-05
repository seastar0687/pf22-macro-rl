# Baseline check (2026-12-01, rerun 2026-12-05)

中文版在前，English version below: [中文](#中文版) · [English](#english-version)

---

## 中文版

**目的。** 在動手做 RL agent 之前，先量清楚現有方法在 13 個 macro 的 CPU
上能做到什麼程度、成本裡真正影響數字的是哪幾項，並算出 RL reward 需要的常數。

**這裡全部沿用 PF22 原本的程式，沒有修改**（讀資料、成本函數、Greedy、SA，
版本 `8ff35f4`）。重現方法見 README。

> **2026-12-05 更新。** 原本用的 `f35bdb4` 裡，Greedy 把偏好區域的中心多乘了一次晶片邊長
> （EricC 發現，Nizar 在 `8ff35f4` 修正），目標點落在晶片外，Greedy 因此把 macro 往右上角推。
> 這份報告的 Greedy 和 SA（從 Greedy 出發）已用修正後的版本重跑；隨機擺放和 reward 常數不受影響，數字不變。

### 設定

| | 1000 × 1000 | 450 × 450 |
|---|---|---|
| 為什麼選 | PF22 的預設 | 晶片比較擠，擺放真的會失敗 |
| 利用率（macro 面積 / 晶片面積） | 10.2 % | 50.3 % |
| 每格大小（20 × 20 格點） | 50 µm | 22.5 µm |

方法：

- **Greedy**：PF22 原本的分區擺放法。
- **隨機**：隨機挑*合法*格點擺放，跑 1,000 局。規則和 RL agent 會遇到的一樣
  （mask：不出界、不重疊、間距 ≥ 10 µm）。
- **SA**：PF22 原本的模擬退火，從 Greedy 的結果出發，跑 30,000 步（PF22 用的預算），
  3 個 seed，優化的是**快速成本**（它的預設）。在 450 上另外跑一組把移動幅度乘
  0.45 的版本，配合比較小的晶片。

兩種成本都來自 PF22 原本的 `CostFunction`，越低越好：

- **快速成本**：HPWL + 4 × timing + 150 × preferred zone。
- **完整成本**：快速成本 + 800 × 塞車（congestion）+ 500 × 熱（thermal）。

兩者都包含違反硬性限制的懲罰。

### 結果

#### 1000 × 1000

| 方法 | 快速成本 | 完整成本 | 塞車佔完整成本 | 沒有重疊 | 間距 ≥ 10 µm |
|---|---:|---:|---:|:-:|:-:|
| Greedy | 122.6 | 16,775 | 85 % | 是 | **否**（1 對，最近 8.3 µm） |
| 隨機，1,000 局平均 | 336.3（標準差 88.8） | 9,392 | 75 % | 是 | 是 |
| 隨機，1,000 局中最好 | 165.3 | 4,502 | | | |
| SA，3 個 seed 平均 | 42.7 | 48,642 | 92 % | 是 | 3 次中 1 次合格（其餘最近 9.5 µm） |

#### 450 × 450

| 方法 | 快速成本 | 完整成本 | 塞車佔完整成本 | 間距 ≥ 10 µm |
|---|---:|---:|---:|:-:|
| Greedy | 207.4 | 7,657 | 88 % | **否**（3 對，最近 5.0 µm） |
| 隨機，成功局的平均 | 342.5（標準差 74.2） | 6,858 | 83 % | 是 |
| SA，原本的移動幅度 | 92.2 | 13,442 | 92 % | **否** |
| SA，移動幅度 × 0.45 | 85.9 | 25,584 | 96 % | **否** |

在 450 上，隨機擺放只有 **56.7 %** 的局能放完。失敗的局卡在 13 個 macro
中的第 6 到第 12 個（中位數第 11 個）。

快速成本和完整成本都會依晶片大小正規化，兩種晶片的數字不能直接互比。

原始資料：[`runs.csv`](experiments/results/baseline_check/runs.csv)、
[`summary.json`](experiments/results/baseline_check/summary.json)、
[`log.txt`](experiments/results/baseline_check/log.txt)。

### 發現

1. **完整成本由塞車主導。** 每種方法的完整成本裡，塞車都佔 75–94 %；HPWL、
   timing、zone 加起來只有幾個百分點。
2. **快速成本和完整成本的結論相反。** SA 的快速成本遠遠最好，完整成本卻最差。
   隨機擺放的完整成本最好，原因只是它把 macro 分散開了。為了縮短連線把 macro
   拉近，正好就是塞車項會懲罰的事。
3. **Greedy 和幾乎每一次 SA 都違反 10 µm 間距規則**（9 次 SA 只有 1 次合格）。它們都沒有重疊。原因出在懲罰的
   大小：`spacing_cost` 對每一對 macro 加上 `((10 − d) / 晶片邊長)²`，再乘權重
   30,000。所以在 1000 晶片上，兩個 macro 就算貼在一起，最多也只扣 3.0 分
   （450 上是 14.8 分）。SA 縮短連線賺到的比這多，所以它接受違規。
4. **450 晶片讓問題變難，而且難得有意義。** 隨機擺放有 43 % 會失敗，多半發生在
   最後幾個。agent 必須學會替最後的 macro 留位置，這在 1000 晶片上從來不需要。
5. **評估成本很便宜。** 快速成本約 0.1 ms，完整成本約 0.5 ms，一整局隨機擺放約
   1 ms。RL 訓練的時間會花在神經網路上，不在模擬器。
6. **RL 有明確的追趕目標。** 在 1000 晶片上，1,000 次隨機擺放中最好的是 165，SA
   約 43。在 50 µm 的格點上，策略能不能接近 43，是還沒有答案的問題。

**Reward 常數**（成功的隨機擺放的快速成本）。存在 `summary.json`，環境會直接讀取。

| 晶片 | mu | sigma |
|---|---:|---:|
| 1000 | 336.3 | 88.8 |
| 450 | 342.5 | 74.2 |

### 還沒做的

- GA 和 Tabu 沒有重跑，它們的數字在 PF22 原本的 `ga_sa_tabu_report.json` 裡。
- SA 每種設定只跑了 3 個 seed。
- 還沒量 20 × 20 格點本身和連續座標相比損失多少。一個做法是把 SA 的結果對齊到
  格點上再重新計分。

### 想請大家確認的問題

1. **間距規則。** RL 的 mask 嚴格要求 10 µm，但 Greedy 和 SA 都違反。要怎麼處理？
   - (a) RL 維持嚴格，報告裡註明 baseline 違規。
   - (b) 把 RL 的 mask 放寬成只要求「不重疊、不出界」，和 PF22 實際上接受的一致。
   - (c) 加一道修正步驟，在計分前把 baseline 的 macro 推開到 10 µm。

   我的建議是 (a) 當主要結果，(b) 當對照組。
2. **晶片大小。** RL 要做 PF22 預設的 1000（利用率 10 %）、比較擠的 450，還是兩個都做？
3. **目標。** 大家同意只優化快速成本、完整成本只拿來*報告*嗎？依照發現 2，照現在的
   設定去優化完整成本，主要效果就是把 macro 分散開。
4. **比較對象和預算。** 最後的比較要放哪些 baseline：Greedy、SA、隨機，再加 GA 和
   Tabu？要不要讓每個方法評估成本的次數一樣多？
5. **格點和順序。** 第一版用 20 × 20 格點、「最大的 macro 先放」的順序，可以嗎？

---

## English version

**Goal.** Before building the RL agents, measure what the existing methods
achieve on the 13-macro CPU, check which cost terms actually drive the
numbers, and get the constants the RL reward needs.

**Everything here reuses the original PF22 code unchanged** (loader, cost
function, Greedy, SA at commit `8ff35f4`). To reproduce, see the README.

> **Update 2026-12-05.** At `f35bdb4`, which this report first used, Greedy scaled the
> preferred-zone centre by the chip size twice (found by EricC, fixed by Nizar in `8ff35f4`),
> so its target lay outside the chip and Greedy pushed macros to the top-right corner. Greedy
> and SA (which starts from Greedy) are rerun with the fix; random placement and the reward
> constants do not depend on it and are unchanged.

### Setup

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

### Results

#### 1000 × 1000

| Method | Fast cost | Full cost | Congestion share of full cost | No overlap | Spacing ≥ 10 µm |
|---|---:|---:|---:|:-:|:-:|
| Greedy | 122.6 | 16,775 | 85 % | yes | **no** (1 pair, closest 8.3 µm) |
| Random, mean of 1,000 | 336.3 (std 88.8) | 9,392 | 75 % | yes | yes |
| Random, best of 1,000 | 165.3 | 4,502 | | | |
| SA, mean of 3 seeds | 42.7 | 48,642 | 92 % | yes | 1 of 3 runs passes (others closest 9.5 µm) |

#### 450 × 450

| Method | Fast cost | Full cost | Congestion share of full cost | Spacing ≥ 10 µm |
|---|---:|---:|---:|:-:|
| Greedy | 207.4 | 7,657 | 88 % | **no** (3 pairs, closest 5.0 µm) |
| Random, mean over successes | 342.5 (std 74.2) | 6,858 | 83 % | yes |
| SA, original move size | 92.2 | 13,442 | 92 % | **no** |
| SA, move size × 0.45 | 85.9 | 25,584 | 96 % | **no** |

On 450, random placement completes only **56.7 %** of episodes. Failed
episodes get stuck at macro 6 to 12 of 13 (median 11).

The fast and full costs are normalised by chip size, so numbers from the two
chips are not directly comparable.

Raw data: [`runs.csv`](experiments/results/baseline_check/runs.csv),
[`summary.json`](experiments/results/baseline_check/summary.json),
[`log.txt`](experiments/results/baseline_check/log.txt).

### Findings

1. **Congestion dominates the full cost.** It is 75–94 % of the full cost for
   every method. HPWL, timing and zone together are only a few percent.
2. **Fast cost and full cost disagree.** SA is by far the best on fast cost,
   but the worst on full cost. Random placement has the best full cost
   simply because it spreads the macros out. Pulling macros together for
   wirelength is exactly what the congestion term punishes.
3. **Greedy and almost every SA run break the 10 µm spacing rule** (1 of 9
   SA runs passes). None of them overlap. The cause is the penalty's scale: `spacing_cost` adds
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
   random placements reaches 165, while SA reaches about 43. Whether a policy
   on a 50 µm grid can get near 43 is the open question.

**Reward constants** (fast cost of successful random placements). These are
stored in `summary.json` and read by the environment.

| Chip | mu | sigma |
|---|---:|---:|
| 1000 | 336.3 | 88.8 |
| 450 | 342.5 | 74.2 |

### Not done yet

- GA and Tabu were not rerun. Their numbers exist in the original
  `ga_sa_tabu_report.json`.
- SA has only 3 seeds per setting.
- Nobody has measured how much the 20 × 20 grid itself costs compared with
  continuous positions. One way would be to snap SA results to the grid and
  re-score them.

### Questions for the group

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

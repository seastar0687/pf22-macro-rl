# 研究計畫：用 DQN（加 Q 值搜尋）與 PPO 做 PF22 CPU 的 macro placement

中文版 · [English version](research_plan_en.md)

- 版本：草案 v0.1（2026-12-01）
- 狀態：方向已定（主打 DQN，加做「Q 值 beam search」和「RL 結果當 SA 起點」）。標 **【待群組】** 的地方是還在等組員確認的設定，文中都先寫了預設值。
- 程式：<https://github.com/seastar0687/pf22-macro-rl>。PF22 原本的程式以 submodule 固定在 `SpeedTomy/PF22_GNN_CPU@f35bdb4`，本計畫不修改它。
- 這份文件的目標：任何人或 AI agent 只看這份文件和 repo，就能重現所有實驗。文中每個數字都對應到程式裡的實際設定；第 2 節以外的程式還沒寫，那些部分是實作規格。

---

## 0. 一頁摘要

> **依據**：[3] Google 的 RL 擺放（主流用 PPO）；[4] MaskPlace，本計畫環境設計的來源；[6] EfficientPlace，RL 加樹搜尋；[7] RL 與 SA 的公平比較爭議；[1] PF22 的程式與報告。

**要解決的問題。** 一顆 CPU 晶片上有 13 個大型功能區塊（macro），例如快取、ALU、記憶體控制器。我們要決定每個區塊放在晶片的哪裡，讓區塊之間的連線短、關鍵連線更短、每個區塊盡量落在它偏好的區域，同時不能重疊、不能出界、彼此至少隔 10 µm。

**做法。** 把「一個一個放 macro」寫成強化學習（RL）問題：晶片切成 20 × 20 的格子，每一步替目前的 macro 選一個格子，13 步放完。比較兩種 RL 演算法：

- **DQN（主打）**：學每一格的「Q 值」，也就是「放這格，之後都好好下，最後能拿幾分」。晶片擺放的主流論文多用 PPO，DQN 很少見。
- **PPO（對照）**：直接學「每一格被選的機率」，是 Google 2021 和 MaskPlace 2022 一路的主流做法。

再加兩個延伸：

- **A. Q 值引導的 beam search**：擺放時不只選 Q 最高的一格，而是同時保留 B 種最有希望的部分擺法往下走，最後挑最好的。
- **B. RL 結果當 SA 起點**：PF22 的模擬退火（SA）原本從 Greedy 的擺法出發。改從 RL 的擺法出發，看能不能更好或更快。這回應了 Cheng、Kahng 等人（ISPD 2023）「RL 在公平比較下打不贏 SA」的爭議。

**研究問題。**

| 編號 | 問題 |
|---|---|
| RQ1 | DQN 和 PPO 能不能學到比「同規則隨機擺放」和「只看眼前一步的格點 Greedy」更好的擺法？兩者誰好？ |
| RQ2 | 在相同的評估預算下，DQN 的 Q 值 beam search 比隨機搜尋、不學習的成本 beam search、PPO 抽樣好多少？ |
| RQ3 | RL 的擺法當 SA 起點，最後結果和收斂速度是否勝過 Greedy 起點？ |
| RQ4 | 給 agent「連線提示」圖層（MaskPlace 的 wire mask）對兩種演算法的影響有多大？ |

**定位（要誠實寫進報告）。** 環境設計沿用 MaskPlace（NeurIPS 2022）的做法：CNN 看格點圖、每步給 reward、合法位置圖、連線提示圖。我們的貢獻在：(1) 第一次在 PF22 benchmark 上做 RL；(2) 把 DQN 正確地用在「合法動作一直在變」的擺放問題，並和 PPO 正面比較；(3) Q 值 beam search；(4) 在公平預算下和 SA 比較，並嘗試 RL 與 SA 合作。

---

## 1. 問題與資料

### 1.1 資料

> **依據**：[1] 資料檔與讀取程式。

資料來自 PF22 的合成 CPU 設計 `cpu_macro_13`（`third_party/PF22_GNN_CPU/code_python_macro/macro_placement_project/data/`），用原本的 `load_design_from_csv` 讀入。

- 13 個 macro，總面積 101,950 µm²。
- 40 條連線（net），每條都只連兩個 macro（38 個不同的 macro 配對，有 2 對有兩條連線）。每條連線有權重 `weight`（1.68～6.12）和關鍵度 `criticality`（1.0～2.5）。
- 晶片是正方形，邊長 `S`：
  - **主實驗 S = 1000 µm**（PF22 預設，利用率 10.2%）；
  - **延伸 S = 450 µm**（利用率 50.3%）**【待群組】**。

下表是 macro 的固定擺放順序（面積由大到小，同面積照名稱排），也就是 RL 每一局放 macro 的順序。偏好區域是 S = 1000 時的座標 (x1, y1, x2, y2)，會隨晶片大小等比例縮放。

| 順序 k | 名稱 | 類型 | 寬 × 高 (µm) | 連線數 | 偏好區域 (S=1000) |
|---:|---|---|---|---:|---|
| 0 | L2_cache_bank | memory | 180 × 130 | 4 | (600, 450, 950, 850) |
| 1 | Memory_controller | io_memory | 120 × 100 | 4 | (700, 250, 980, 650) |
| 2 | L1_cache_bank | memory | 120 × 90 | 6 | (500, 400, 850, 750) |
| 3 | IO_block | io | 130 × 80 | 3 | (800, 50, 990, 950) |
| 4 | MMU | memory | 95 × 75 | 5 | (500, 300, 800, 650) |
| 5 | NoC_router | interconnect | 80 × 80 | 5 | (450, 350, 750, 700) |
| 6 | ALU_cluster | compute | 90 × 70 | 6 | (300, 350, 600, 650) |
| 7 | FPU_unit | compute | 85 × 65 | 5 | (300, 250, 650, 600) |
| 8 | Register_file | compute | 80 × 60 | 7 | (250, 350, 550, 700) |
| 9 | LSU | memory | 75 × 60 | 6 | (450, 350, 750, 700) |
| 10 | Control_unit | control | 70 × 55 | 8 | (200, 450, 550, 800) |
| 11 | PMU | power | 70 × 55 | 10 | (20, 20, 300, 250) |
| 12 | PLL | clock | 60 × 50 | 11 | (20, 750, 250, 980) |

### 1.2 合法性（硬性限制）

> **依據**：[1] `spacing_cost` 的距離定義；[2] Greedy 與 SA 違反間距的實測；[12] 用 action mask 強制限制。

一個擺法合法，要同時滿足：

1. 每個 macro 完全在晶片內；
2. 任兩個 macro 不重疊；
3. 任兩個 macro 的矩形距離 ≥ 10 µm **【待群組：可能放寬成 0，也就是只禁止重疊】**。矩形距離的定義和 PF22 的 `spacing_cost` 相同：`dist = hypot(dx, dy)`，其中 `dx`、`dy` 是兩個矩形在 x、y 方向的空隙（重疊時為 0）。

RL 透過 action mask 強制滿足這三條，所以 RL 產生的每個完成擺法都合法。PF22 的 Greedy 和 SA 只把第 3 條當成很輕的懲罰，實測都會違反（見 `REPORT.md`）。

### 1.3 成本函數（越低越好）

> **依據**：[1] 成本公式與權重（`model/costs.py`、`model/rules.py`）；[8] HPWL 和時序是 placement 的標準目標；[9] RUDY 塞車估計；[2] 塞車佔完整成本 75–94% 的實測。

全部沿用 PF22 的 `CostFunction`，權重是 `model/rules.py` 的 `DEFAULT_COST_WEIGHTS`。記 macro 中心為 (cx, cy)。

**快速成本（RL 的優化目標，也是主要評估指標）**

$$C_{\text{fast}} = 1\cdot\text{HPWL} + 4\cdot\text{Timing} + 150\cdot\text{Zone}$$

- **HPWL（線長）**：每條連線兩端中心的曼哈頓距離，除以 `S + S` 正規化，乘上連線權重後加總：
  $\text{HPWL} = \sum_{\text{net}} w \cdot d,\quad d = (|cx_a - cx_b| + |cy_a - cy_b|) / (2S)$
- **Timing（時序代理）**：$\sum_{\text{net}} \text{crit}\cdot w \cdot d^2$，越關鍵、越遠的連線罰得越重。
- **Zone（區域懲罰）**，兩部分相加：
  - 偏好區域：中心到偏好區域的距離 `dz`（在區域內為 0），罰 $(dz / \sqrt{2}S)^2$；
  - 邊緣懲罰：只對類型 `io`、`clock`、`power` 的 macro（IO_block、PLL、PMU），中心到最近晶片邊緣的距離超過 `0.2·S` 的部分 `over`，罰 $(over / 0.2S)^2$。

擺法合法時，重疊、出界、間距三項懲罰都是 0，快速成本就等於上式。

**完整成本（只報告，不優化）**

$$C_{\text{full}} = C_{\text{fast}} + 800\cdot\text{Congestion} + 500\cdot\text{Thermal}$$

塞車（Congestion）用簡化的 RUDY 估計，熱（Thermal）用功率密度擴散估計，都由 PF22 的 `CostFunction(fast_mode=False)` 計算。baseline 檢查發現塞車佔完整成本 75–94%，所以完整成本主要在獎勵「把 macro 分散」，這是只優化快速成本的原因 **【待群組確認】**。

---

## 2. 環境（MDP）

> **依據**：[10] MDP 的定義；[3][4] 把擺放寫成「一次放一個 macro、在格點上選位置」的序列決策。

> 這一節的內容已經實作並測試過：`experiments/macro_rl/core.py`、`env.py`、`gym_env.py`，27 項測試在 `experiments/tests/`。

### 2.1 一局怎麼進行

> **依據**：[3][4] 一次放一個 macro 的做法。

1. 晶片切成 n × n = 20 × 20 的格子。S = 1000 時每格 50 µm；S = 450 時每格 22.5 µm。
2. 一局有 13 步。第 k 步（k = 0…12）放表 1.1 中順序 k 的 macro。
3. 每一步，agent 選一個格子，當作目前 macro 的**左下角**。
4. 13 個都放完，或下一個 macro 已經沒有合法格子時，這局結束。

### 2.2 State（狀態）

> **依據**：[10] 馬可夫狀態：目前狀態已包含決定未來所需的全部資訊。

第 k 步的完整狀態是「前 k 個 macro 各自的左下角座標」。因為順序固定，這就決定了一切：下一個要放誰、哪些格子還合法、目前的成本。

### 2.3 Action（動作）與 mask

> **依據**：[12] 在 policy gradient 中把不合法動作 mask 掉；[13] 動作空間設計（含 masking）的實證比較；[4] MaskPlace 的 position mask。

- 動作 `a ∈ {0, …, 399}`。`row, col = divmod(a, 20)`；左下角座標 `x = col · S/20`，`y = row · S/20`。row 0 在晶片最下面。
- **Action mask**：一個長度 400 的布林陣列，標出目前 macro 可以放的格子。格子合法的條件：
  - `x + w ≤ S` 且 `y + h ≤ S`（不出界）；
  - 和每個已放 macro 的矩形距離 ≥ `min_spacing`（預設 10 µm；距離 ≥ 10 µm 時一定不重疊）。
  - 比較時容許 1e-9 的浮點誤差。
- 環境的 `action_masks()` 回傳這個陣列。選到不合法的動作會直接報錯，演算法必須保證只選合法動作。

### 2.4 狀態轉移

> **依據**：[10] 確定性轉移與 episode 結束條件。

確定性的：把目前 macro 放到選定位置，換下一個 macro，重新計算下一個 macro 的合法格子。下一個 macro 沒有任何合法格子時，這局以**失敗**結束。環境沒有任何隨機性。

### 2.5 Reward

> **依據**：[11] potential-based reward shaping 不改變最佳策略；[4] 用每步線長增量當 reward；[14][15] reward 縮放對 PPO 等演算法的影響；[10] 有限長度的 episode 可以用 γ = 1；[2] μ、σ 的來源。

**正規化常數。** 用 1,000 次「同規則隨機擺放」中成功那些局的快速成本，算出平均 μ 和標準差 σ（`experiments/baseline_check.py`，結果存在 `results/baseline_check/summary.json` 的 `reward_norm`）：

| 晶片 | μ | σ | 樣本數 |
|---|---:|---:|---:|
| 1000 | 336.33 | 88.84 | 1,000 |
| 450 | 342.54 | 74.20 | 567 |

除以 σ 是為了讓 reward 的量級落在個位數，神經網路比較好學；減掉 μ 讓「和隨機一樣好」的擺法總分是 0。

**每步給（`reward_mode="dense"`，本計畫兩個演算法都用這個）。** 記 $C_k$ 為放完前 k 個 macro 後的「部分快速成本」：只算兩端都已放好的連線的 HPWL 和 Timing，加上已放 macro 的 Zone。$C_0 = 0$。

$$r_k = -\frac{C_{k+1} - C_k}{\sigma} + \mathbf{1}[k = 12]\cdot\frac{\mu}{\sigma}$$

一局成功時的總分：

$$\sum_{k=0}^{12} r_k = \frac{\mu - C_{\text{fast}}}{\sigma}$$

- 每一步的 reward 都反映「這一步讓成本增加多少」，是真實的訊號。
- 最後一步多加的 μ/σ（1000 晶片是 3.79）是固定的完成獎勵，每一局成功都一樣，不影響哪種擺法比較好。它的作用是讓成功的總分落在 0 附近以上，和失敗的 −10 拉開距離。
- 這是 potential-based reward shaping（Ng、Harada、Russell 1999）：勢能 $\Phi(s) = -C/\sigma$，結束狀態的勢能定為 0。理論保證這樣給 reward 不改變最佳策略，只讓學習變快。MaskPlace 也用每步的線長增量當 reward。

**放不下（失敗）。** 放完第 k 個後，第 k+1 個沒有合法格子：這一步的 reward 設為 $-10 - \sum_{j<k} r_j$，所以失敗局的總分固定是 **−10**。隨機擺放中最差的成功局大約是 −4 到 −5，−10 明顯更差。

**只在最後給（`reward_mode="terminal"`，只當對照）。** 前 12 步 reward 為 0，最後一步給 $(\mu - C_{\text{fast}})/\sigma$。失敗同樣是 −10。

**折扣因子 γ = 1。** 一局最多 13 步，不需要折扣；γ = 1 也讓總分剛好等於上面的成本公式。

### 2.6 Observation（agent 看到的東西）

> **依據**：[16] 把盤面寫成多張特徵圖層給 CNN；[4][5] position mask 與 wire mask；[18] 人工輸入特徵能明顯加速學習；[17] 不給人工特徵的對照（運算量大時）。

每一步給 agent 一個 dict：

**`grid`：形狀 (C, 20, 20) 的 float32 圖層，數值在 [0, 1]。** 陣列索引是 `[channel, row, col]`。

| 圖層 | 內容 |
|---|---|
| 0～12 | 第 j 個 macro 若已放好，標出它覆蓋到的格子（覆蓋面積 > 0 的格子為 1），否則全 0 |
| 13 | 目前 macro 的合法格子（就是 action mask 排成 20 × 20） |
| 14（選用） | **連線提示**：目前 macro 放在每一格時，快速成本會增加多少，縮放到 0～1（見下） |

- 不給提示時 C = 14，給提示時 C = 15。
- 因為順序固定，第 j 張圖永遠代表同一個 macro，所以網路可以學到「第 5 張和第 0、1、3 張有連線」這類固定關係。

**連線提示的算法（`wire_channel=True`）。** 對每個格子 a，算出目前 macro k 放在那裡時部分快速成本的增加量 $\Delta(a)$（只算和已放 macro 之間的連線，加上自己的 Zone）。在合法格子上做 min-max 縮放：

$$H(a) = \frac{\Delta(a) - \min_{\text{legal}}\Delta}{\max_{\text{legal}}\Delta - \min_{\text{legal}}\Delta}$$

不合法的格子 H = 1；若所有合法格子的 Δ 幾乎相同（差距 < 1e-12），合法格子都設 0。$\Delta(a)/\sigma$ 剛好就是「選 a」這一步的 reward（差一個負號），所以提示等於「選之前先看到這一步每個選項的 reward」。這和 MaskPlace 的 wire mask 是同一個概念；MaskPlace 只算 HPWL，我們算整個快速成本。

**`vec`：長度 15 的 float32 向量。**

| 位置 | 內容 |
|---|---|
| 0～12 | 目前是第幾步的 one-hot |
| 13 | 目前 macro 的寬 / S |
| 14 | 目前 macro 的高 / S |

一局結束後的 observation：成功結束時，合法格子圖層和 `vec` 全為 0；失敗結束時，合法格子圖層全為 0，`vec` 仍指向放不下的那個 macro。結束狀態不會被拿來算任何目標值，所以這兩種情況都不影響學習。

**實驗因子 H（提示）。** H = 0 不給提示，H = 1 給。兩種都要跑（RQ4）。**哪一種當主設定尚未定案**：使用者原本傾向預設不給；目前建議先跑 H = 1，因為它比較可能在有限時間內學起來。

### 2.7 待補的環境改動

> **依據**：[1] `min_spacing` 對應 PF22 的 `min_spacing_um`。

- `EnvConfig` 加一個 `min_spacing` 參數（預設 10.0），傳給 `GridProblem`，讓「只禁止重疊」的版本只要改設定。
- 其他部分已完成。

---

## 3. 共用的神經網路

PPO 和 DQN 用同一個網路主體（backbone），只有最後的輸出頭不同。

### 3.1 為什麼用 CNN

> **依據**：[19] 全卷積網路做逐格（逐像素）輸出；[4] 用 CNN 把擺放當成看圖；[16] 用 CNN 讀棋盤；[18] global pooling 補全局資訊。

- 格點上「哪一格好」主要取決於它附近有什麼。CNN 用同一組濾鏡掃過整張圖，「靠近有連線的 macro 比較好」這種規則只要學一次，每個位置都適用。
- 攤平成 400 個數字再用全連接網路（MLP），資訊量一樣，但網路不知道哪些格子相鄰，同一條規則要在 400 個位置各學一次，資料效率差很多。
- 輸出也保持 20 × 20 的形狀（全卷積輸出）：第 (row, col) 格的分數直接由輸入圖上同一位置附近的內容算出來。
- CNN 只看得到附近，所以再加「全域池化分支」補上全局資訊。這是 KataGo 用的做法（global pooling）。

### 3.2 輸入的組合

> **依據**：[21] CoordConv：給 CNN 明確的座標圖層。

把三樣東西疊成一張 (C + 17, 20, 20) 的圖：

1. `grid` 的 C 張圖層（14 或 15）；
2. `vec` 的 15 個數，每個數複製成一整張 20 × 20 的圖（讓每一格都知道「現在是第幾步、這個 macro 多大」）；
3. 2 張座標圖：第 (row, col) 格的值分別是 `(col + 0.5)/20` 和 `(row + 0.5)/20`。偏好區域和邊緣懲罰都和絕對位置有關，CNN 本身只看相對關係，所以要明確給座標（CoordConv 的做法）。

輸入通道數：H = 0 時 31，H = 1 時 32。

### 3.3 架構

> **依據**：[20] 殘差區塊（ResNet）；[18] global pooling bias 結構；[22] orthogonal 初始化；[28] PPO 實作慣用的輸出層 gain（0.01、1）。

通道寬度 `c = 32`（若試跑顯示時間足夠可改 64，要在設定檔記錄）。不使用 BatchNorm（RL 的資料分佈會變，BatchNorm 容易不穩）。

```
輸入 x: (B, C+17, 20, 20)
stem:      Conv3x3(C+17 → c, padding=1) → ReLU
block 1:   ResBlock(c)
block 2:   ResBlock(c) → GlobalPoolBias(c)
block 3:   ResBlock(c)
block 4:   ResBlock(c) → GlobalPoolBias(c)
→ 特徵圖 F: (B, c, 20, 20)

ResBlock(c):        y = ReLU(x + Conv3x3(ReLU(Conv3x3(x))))      # 兩層都是 c→c、padding=1
GlobalPoolBias(c):  g = concat(mean_hw(x), max_hw(x))  # (B, 2c)
                    y = x + Linear(2c → c)(g)[:, :, None, None]  # 全局摘要加回每一格

格子分數頭 cell_head(F):  Conv1x1(c → c/2) → ReLU → Conv1x1(c/2 → 1) → 攤平成 (B, 400)
全局頭   global_head(F):  concat(mean_hw(F), max_hw(F)) → Linear(2c → 64) → ReLU → (B, 64)
```

- 最大感受野：stem 加 8 層 3×3 卷積，一格能直接看到 19 × 19 的範圍，再加上兩次全域池化。
- 參數量：c = 32 時約 9 萬，c = 64 時約 34 萬。
- 初始化：隱藏層用 orthogonal 初始化，gain = √2；輸出層 gain 見各演算法。
- 計算裝置：MPS（Mac GPU）。2026-12-01 在 Apple M4 上實測：batch 256 做一次 forward+backward，CPU 約 1.5–2.2 秒，MPS 約 66 ms；用 CPU 跑一次 500,000 步的 PPO 約要 5 小時。所以正式結果改用 MPS 跑，設定檔記錄裝置。要逐位元重現和跑測試時仍以 CPU 為準。

兩個演算法怎麼用這兩個頭：

| | 格子分數頭（400 個數） | 全局頭（64 維） |
|---|---|---|
| PPO | 策略的 logits（每格被選的未正規化分數） | 接 Linear(64→1) 得到價值 V(s) |
| DQN（Dueling） | 優勢 A(s, a) | 接 Linear(64→1) 得到盤面值 V(s) |

---

## 4. PPO

### 4.1 PPO 是怎麼運作的

> **依據**：[23] REINFORCE；[24] 策略梯度定理；[27] actor-critic 與熵正則化；[25] GAE；[26] PPO 與 clip 目標；[12] 不合法動作 mask 對 policy gradient 的影響。

**策略。** 網路輸出一組機率 π(a | s)，代表在盤面 s 選格子 a 的機率。不合法格子的 logit 設成負無限大，機率就是 0。

**目標。** 調整網路參數 θ，讓一局的期望總分最大。

**策略梯度的直覺。** 一個選擇的結果比預期好，就提高它的機率；比預期差，就降低。「比預期好多少」叫 **advantage** A(s, a)。更新方向是

$$\nabla_\theta J \approx \mathbb{E}\left[\nabla_\theta \log \pi_\theta(a\mid s)\cdot A(s,a)\right]$$

**價值網路（critic）。** 要知道「預期」是多少，需要另一個輸出 V(s)：從盤面 s 開始照目前策略下，預期最後能拿幾分。

**GAE（估 advantage 的方法）。** 先算每一步的 TD 誤差：

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

（局結束時 $V(s_{t+1}) = 0$。）它代表「這一步的實際 reward 加上下一步的預期，比原本的預期多了多少」。GAE 把之後幾步的 δ 加權累加：

$$\hat A_t = \sum_{l\ge 0} (\gamma\lambda)^l\,\delta_{t+l}$$

- λ = 1：等於「一路看到局結束的實際總分減掉 V(s_t)」，很準但跳動大。
- λ = 0：只看下一步，穩但會被不準的 V 帶偏。
- λ = 0.95 介於兩者之間。價值網路的學習目標是 $\hat R_t = \hat A_t + V(s_t)$。

**Clip（PPO 名字的由來）。** 用同一批資料更新好幾次時，新策略可能離收集資料時的舊策略太遠，更新就不可靠。PPO 計算機率比

$$\rho_t = \pi_\theta(a_t\mid s_t)\,/\,\pi_{\text{old}}(a_t\mid s_t)$$

並把它限制在 [1 − ε, 1 + ε]：

$$L^{\text{clip}} = \mathbb{E}_t\left[\min\big(\rho_t \hat A_t,\ \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\right]$$

**總損失**（要最小化）：

$$L = -L^{\text{clip}} + c_v\,\mathbb{E}\big[(V_\theta(s_t) - \hat R_t)^2\big] - c_e\,\mathbb{E}\big[\mathcal H(\pi_\theta(\cdot\mid s_t))\big]$$

最後一項是熵（entropy），鼓勵策略保持一點隨機性，避免太早只會一種擺法。

**一輪訓練的流程。**

1. 用目前的策略在多個環境裡玩固定步數，記錄每一步的 (s, a, r, 是否結束, π_old(a|s), V(s))。局結束就自動重開，繼續累計。
2. 用 GAE 算出每一步的 $\hat A$ 和 $\hat R$；$\hat A$ 在每批資料內標準化（減平均、除標準差）。
3. 把這批資料打亂，切成小批，用上面的損失更新 K 遍。
4. 丟掉這批資料（PPO 是 on-policy，只能用目前策略收集的資料），回到步驟 1。

**mask 對 PPO 的影響。** 機率、機率比和熵都只在合法格子上算。sb3-contrib 的 MaskablePPO 會在收集資料時記錄每一步的 mask，更新時套用同一個 mask。

### 4.2 我們的 PPO 設計

> **依據**：[29] Stable-Baselines3；[12] MaskablePPO 依據的 masking 方法；[26][29] clip 0.2、λ 0.95、學習率 3e-4 等預設值；[15][28] 超參數與實作細節（advantage 標準化、梯度裁切、共用主體）。

**實作方式。** 用 sb3-contrib 2.9.2 的 `MaskablePPO`，搭配自訂的 policy 類別（繼承 `MaskableActorCriticPolicy`）：

- features extractor = 第 3 節的網路，輸出「400 個格子分數」和「64 維全局特徵」串接成的 464 維向量；
- `mlp_extractor` 把它拆成 `latent_pi`（前 400 維）和 `latent_vf`（後 64 維）；
- `action_net` 換成恆等映射（格子分數就是 logits）；`value_net = Linear(64 → 1)`；
- actor 和 critic 共用同一個主體（`share_features_extractor=True`）；
- 初始化：格子分數頭最後一層 gain 0.01（一開始接近均勻抽樣），value 頭 gain 1。

**超參數（預設值）：**

| 參數 | 值 | 說明 |
|---|---|---|
| 平行環境數 `n_envs` | 8 | `DummyVecEnv` |
| 每個環境每輪步數 `n_steps` | 128 | 一輪共 1,024 步，約 79 局 |
| 小批大小 `batch_size` | 256 | 一輪切成 4 批 |
| 每輪更新遍數 `n_epochs` | 4 | |
| 學習率 | 3e-4，固定 | Adam |
| γ / λ | 1.0 / 0.95 | |
| clip ε | 0.2 | |
| `ent_coef` c_e | 0.01 | |
| `vf_coef` c_v | 0.5 | |
| `max_grad_norm` | 0.5 | |
| advantage 標準化 | 是 | |
| 總訓練步數 | 500,000 環境步（約 38,000 局） | 試跑後確認，見第 10 節 |
| reward | dense，第 2.5 節 | |

**擺放（推論）方式。**

- **決定性**：每一步選合法格子中機率最高的那一格。
- **抽樣**：每一步照 π(a | s) 在合法格子中抽一格（溫度 1）。
- **PPO beam search（對照組，選做）**：見第 6.4 節。

**訓練中記錄**：每 25,000 步做一次評估（第 9.2 節 E1），存 `progress.csv` 和 checkpoint。

---

## 5. DQN

### 5.1 DQN 是怎麼運作的

> **依據**：[30] Q-learning；[10] Bellman 方程與 ε-greedy；[32] DQN（replay、target network）；[31] experience replay；[33] Double DQN；[34] Dueling 架構。

**Q 值。** $Q(s, a)$ 代表「在盤面 s 選格子 a，之後都照最好的方式下，最後能拿到的總分」。知道 Q 就能直接下：每一步選 Q 最大的合法格子。

**Bellman 方程。** 最佳的 Q 滿足

$$Q^*(s,a) = r + \gamma \max_{a'} Q^*(s', a')$$

（局結束時右邊只有 r。）意思是：這一步的值等於這一步拿到的 reward，加上下一個盤面最好選擇的值。

**Q-learning。** 用網路 $Q_\theta$ 近似 Q。每拿到一筆經驗 (s, a, r, s')，就讓 $Q_\theta(s, a)$ 往「目標值」$y = r + \gamma \max_{a'} Q(s', a')$ 靠近。

**DQN 的兩個穩定技巧（Mnih 等人 2015）。**

1. **Replay buffer（回放記憶體）**：把經驗存起來，每次隨機抽一批來學。好處是打散連續步驟之間的相關性，而且同一筆經驗可以重複使用。
2. **Target network（目標網路）**：算目標值時用一份更新較慢的網路複本 $Q_{\bar\theta}$，每隔一段時間才從主網路複製一次。目標不會跟著主網路一直跳動，學習比較穩。

**Double DQN（van Hasselt 等人 2016）。** 用同一個網路「挑最大值」又「估最大值」，會系統性高估，因為雜訊大的格子比較容易被挑中。改成主網路挑、目標網路估：

$$a^* = \arg\max_{a'} Q_\theta(s', a'),\qquad y = r + \gamma\, Q_{\bar\theta}(s', a^*)$$

**Dueling 架構（Wang 等人 2016）。** 把 Q 拆成兩部分：

- **V(s)（盤面值）**：這個盤面整體值多少分，和選哪一格無關；
- **A(s, a)（優勢）**：選 a 比「這個盤面上所有合法格子的平均」好多少。

$$Q(s,a) = V(s) + A(s,a) - \frac{1}{|\mathcal L(s)|}\sum_{a'\in\mathcal L(s)} A(s,a')$$

$\mathcal L(s)$ 是合法格子集合。減掉平均讓 V 和 A 分工明確：盤面好壞全由 V 負責，A 只負責排出格子之間的高低。很多格子其實差不多好，盤面好壞只要在 V 學一次，一次更新就同時影響所有格子的 Q。

**探索：ε-greedy。** 機率 ε 隨機選一個合法格子，其餘時候選 Q 最大的合法格子。ε 從 1 逐漸降到 0.05。

### 5.2 我們的 DQN 設計

> **依據**：[36] 在 DQN 中排除不合法動作；[13] masking 的實證比較；[32] Huber 損失、更新比例、目標網路同步的慣例；[35] Adam；[29] 省記憶體的 replay 存法（SB3 的 `optimize_memory_usage`）；[37][38] 未採用的延伸（n-step、PER、noisy net）。

SB3 的 DQN 不支援 action mask，所以 DQN 要自己寫（`experiments/macro_rl/dqn.py`，PyTorch）。**mask 必須套用在下面四個地方**，漏掉任何一個都會學歪：

| 位置 | 做法 |
|---|---|
| ① 探索 | ε 的那部分只從合法格子中均勻抽 |
| ② 選動作 | 不合法格子的 Q 設成 −∞ 再取 argmax |
| ③ 算目標值 | Double DQN 的 $a^*$ 只在 **s' 的合法格子**中挑；所以 replay buffer 要存 s' 的 mask |
| ④ Dueling 的平均 | 只對合法格子平均（不合法格子的 A 是沒意義的值） |

**網路。** 第 3 節的主體：格子分數頭輸出 A(s, ·)，全局頭接 Linear(64 → 1) 輸出 V(s)，再照上面的 Dueling 公式組合。輸出層 gain 1。

**Replay buffer。**

- 容量 100,000 筆。
- 每筆存：observation、動作、reward、是否結束、這一步的合法格子（④ 要用）。
- s' 和 s' 的 mask 不另外存，直接用「同一個環境的下一筆經驗」的 observation（mask 就是其中的第 13 張圖層）。局結束的那一筆不需要 s'，因為目標值只有 r。
- 為了省記憶體，`grid` 存成 uint8：0/1 的圖層直接存，提示圖層乘 255 取整（誤差 ≤ 0.002）。8 個環境各用一段環形陣列。總記憶體約 600 MB。

**每一次訓練更新：**

1. 從 buffer 均勻抽 64 筆 (s, a, r, done, mask(s), s', mask(s'))。
2. 主網路對 s' 算 Q，只在 mask(s') 內取 argmax 得 $a^*$；目標網路算 $Q_{\bar\theta}(s', a^*)$。
3. 目標 $y = r + (1 - \text{done})\cdot Q_{\bar\theta}(s', a^*)$（γ = 1），不對 y 回傳梯度。
4. 損失 = Huber（smooth L1，δ = 1）[$Q_\theta(s, a) - y$]，對 64 筆取平均。
5. Adam 更新；梯度 L2 範數裁切到 10。
6. 每 1,000 次更新，把主網路複製到目標網路。

**收集經驗與訓練的節奏：**

```
初始化 8 個環境、主網路、目標網路、buffer
for 每個向量步 t（每次 8 個環境各走一步）:
    ε = 線性從 1.0 降到 0.05（在總步數的前 30% 內），之後固定 0.05
    每個環境：機率 ε 從合法格子均勻抽，否則選合法格子中 Q 最大的
    把 8 筆經驗存進 buffer；結束的環境自動重開
    若 buffer 已有 ≥ 5,000 筆：做 1 次訓練更新（上面 1～6）
```

也就是每收集 8 筆經驗做 1 次 64 筆的更新，平均每筆經驗被學 8 次（和 Atari DQN 的比例相同）。

**超參數（預設值）：**

| 參數 | 值 |
|---|---|
| 平行環境數 | 8 |
| buffer 容量 | 100,000 筆 |
| 開始學習前的隨機步數 | 5,000 |
| 小批大小 | 64 |
| 每收集 8 筆做 1 次更新 | 是 |
| 學習率 | 1e-4，固定（Adam） |
| γ | 1.0 |
| ε | 1.0 → 0.05，前 30% 線性下降 |
| 目標網路同步 | 每 1,000 次更新，直接複製 |
| 損失 | Huber, δ = 1 |
| 梯度裁切 | L2 範數 10 |
| 總訓練步數 | 和 PPO 相同（預設 500,000 環境步） |
| reward | dense，第 2.5 節 |

不做 n-step return、PER（優先回放）、noisy net。時間夠再當延伸。

**擺放（推論）方式。**

- **決定性**：每步選 Q 最大的合法格子。
- **抽樣（Boltzmann）**：每步在合法格子中照 $\exp(Q(s,a)/\tau)$ 的比例抽。τ 在試跑時從 {0.02, 0.05, 0.1} 選一個，用調參專用的 seed（第 11.2 節），之後固定。
- **Q 值 beam search**：第 6 節。

---

## 6. 延伸 A：Q 值引導的 beam search

### 6.1 想法

> **依據**：[39][40] 用神經網路解組合最佳化時的 beam search；[16] 網路加搜尋（AlphaGo）；[6] 擺放問題中的 RL 加樹搜尋。

決定性擺放每一步只走 Q 最大的那一格。只要某一步估錯，後面就回不去了。beam search 同時保留 B 種「目前看起來最好」的部分擺法一起往下走：

- B = 1 就是決定性擺放；
- B 越大，搜尋越廣，花的評估也越多。

這個思路和 AlphaGo「網路加搜尋」、EfficientPlace（ICML 2024）「RL 加樹搜尋」相同，但簡單得多。DQN 替每一格都估了「選它之後的最終總分」，天生適合拿來排序候選。

### 6.2 分數怎麼算

> **依據**：[10] Q 值是未來總分的估計，加上已得的 reward 就是整局總分的估計。

第 k 步、某條 beam 已經拿到的 reward 總和是 $G_k = \sum_{j<k} r_j = -C_k/\sigma$。對每個合法格子 a，「選 a 之後的最終總分」估計為

$$\text{score}(a) = G_k + Q_\theta(s_k, a)$$

同一步的所有候選都在估同一個量，也就是整局總分 $(\mu - C_{\text{fast}})/\sigma$，所以可以跨 beam 比較。

### 6.3 演算法

> **依據**：[39][40] beam search 的標準流程。

```
beams = [空盤面]，G = 0
for k = 0 … 12:
    candidates = []
    for 每條 beam:
        mask = 這條 beam 上 macro k 的合法格子
        若 mask 全為 False：這條 beam 淘汰（放不下）；continue
        Q = 主網路(這條 beam 的 observation)        # 所有 beam 合成一批算
        for 每個合法 a: candidates.append((G_beam + Q[a], beam, a))
    若 candidates 為空：回報失敗
    依 score 由大到小取前 B 個（同分時取動作編號小的），各自放下 macro k、
    更新 G_beam += r_k，成為新的 beams
回傳：B 條完成的擺法中快速成本最低的那個
```

- 因為擺放順序固定，不同 beam 的子節點一定互不相同，不需要去重複。
- 預算計算：13 次批次網路推論（每批最多 B 個盤面），最後 B 個完整擺法各算一次快速成本。**比較時以「B 個完整擺法」當作評估預算**，和其他方法的「評估 K 個擺法」對齊（K = B）。
- B ∈ {1, 4, 16, 64, 256, 1024}。

### 6.4 對照組（回答「是 Q 值有用，還是搜尋本身有用」）

> **依據**：[41] 以「抽樣 N 次取最好」當比較基準；[7] 相同預算下的公平比較。

| 方法 | 分數 | 用途 |
|---|---|---|
| DQN Q 值 beam | $G_k + Q(s_k, a)$ | 主角 |
| **成本 beam（不學習）** | $G_k + r_k(a)$，也就是只看到這一步為止的成本 | 搜尋相同、不用學習。B = 1 時就是「格點 Greedy」 |
| PPO 機率 beam（選做） | $\sum_j \log \pi(a_j\mid s_j)$ | 用 PPO 做同樣的搜尋 |
| 隨機 best-of-B | 隨機擺 B 次取最好 | 不學習、不搜尋 |
| PPO 抽樣 best-of-B | PPO 抽樣擺 B 次取最好 | PPO 的自然用法 |
| DQN Boltzmann best-of-B | DQN 抽樣擺 B 次取最好 | 區分「抽樣」和「beam」 |

---

## 7. 延伸 B：RL 結果當 SA 的起點

### 7.1 想法

> **依據**：[42] 模擬退火；[43] SA 用於 placement（TimberWolf）；[7] RL 與 SA 的比較爭議；[44] 用機器學習替啟發式演算法提供起始解。

PF22 的 SA 從 Greedy 的擺法出發，在連續座標上做 30,000 次小修改。Cheng、Kahng 等人（ISPD 2023）指出，公平比較時 SA 不輸 Google 的 RL。我們測試另一種關係：**RL 不和 SA 對打，而是替 SA 找一個更好的起點**。RL 擅長快速給出整體不錯的配置，SA 擅長在連續座標上細修。

### 7.2 做法

> **依據**：[1] PF22 的 SA 實作與參數。

SA 一律用 PF22 原本的 `algorithms/simulated_annealing.optimize`：

- 優化快速成本（`CostFunction(fast_mode=True)`）；
- 起始溫度 10、結束溫度 0.05，幾何降溫；
- 移動幅度從 80 µm 幾何縮小到 5 µm（450 晶片乘 0.45）；
- 每步 15% 機率交換兩個 macro，否則隨機移動一個；
- `history_every = 500`，記錄最佳成本隨步數的變化。

起點（S = 1000，每個起點跑 SA seed 0、1、2）：

| 起點 | 怎麼產生 | 執行次數 |
|---|---|---|
| S1 PF22 Greedy | `zone_greedy_placement`（現有 baseline） | 3 |
| S2 DQN | 每個訓練 seed 的 DQN beam search（B = 64）最佳擺法 | 3 × 3 = 9 |
| S3 PPO | 每個訓練 seed 的 PPO 抽樣 best-of-64 | 9 |
| S4 隨機（控制組） | 隨機擺 64 次取最好，取 3 組 | 9 |
| S5 成本 beam（控制組） | 不學習的成本 beam，B = 64 | 3 |

- S4、S5 用來分辨「RL 的起點有幫助」，還是「任何一個不錯的起點都有幫助」。
- SA 步數做兩種：**3,000 步和 30,000 步**。好起點的效果在預算小的時候應該更明顯。

### 7.3 記錄

> **依據**：[2] SA 結果違反間距的實測。

- SA 最終的快速成本、完整成本、是否違反間距、最小間距。
- 最佳成本隨 SA 步數的曲線（history）。
- 「達到 Greedy 起點 SA 最終平均成本所需的步數」。

注意：SA 的移動會破壞 10 µm 間距（第 1.2 節），所以 SA 的結果要另外標示合法性，不能直接和 RL 的合法擺法並列為同一等級。

---

## 8. Baselines

> **依據**：[1][2] PF22 的 Greedy、SA、GA、Tabu 與 baseline 檢查；[41] 隨機抽樣取最好的基準。

| 方法 | 設定 | 合法性 |
|---|---|---|
| 隨機格點擺放 | 每步從合法格子均勻抽；第 i 次用 `np.random.default_rng([seed, i])`；best-of-K | 合法 |
| 格點 Greedy | 每步選快速成本增加最少的合法格子（= 成本 beam，B = 1） | 合法 |
| 成本 beam | 第 6.4 節，B ∈ {4…1024} | 合法 |
| PF22 Greedy | 原本的 `zone_greedy_placement` | 沒有重疊，違反間距 |
| PF22 SA | 從 Greedy 出發，30,000 步，seed 0/1/2 | 沒有重疊，違反間距 |
| PF22 GA、Tabu | **【待群組】** 是否納入；納入的話用原本的預設參數，跑 3 個 seed | 待測 |

前四項不需要訓練。PF22 Greedy、SA 的數字已經在 `results/baseline_check/`。

---

## 9. 評估

### 9.1 指標

> **依據**：[1] 成本分項；[7] 同時報告執行時間與評估次數。

| 指標 | 說明 |
|---|---|
| **快速成本**（主要） | 越低越好；只對完成的擺法計算 |
| 成功率 | 放完 13 個的局數比例；1000 晶片上預期接近 100%，450 晶片上是重要指標 |
| 總分（return） | 成功時為 (μ − C)/σ，失敗為 −10 |
| 完整成本與分項 | HPWL、Timing、Zone、塞車、熱；只報告 |
| 合法性 | 是否重疊、出界、最小間距 |
| 時間 | 訓練時間、擺一次的時間 |
| 評估次數 | 計算了幾個完整擺法的成本（訓練中的局也算） |

### 9.2 評估流程

> **依據**：[45] 學習曲線與多 seed 的報告方式；[41] best-of-K；[7] 連訓練成本一起算的預算比較。

**E1 學習曲線。** 訓練中每 25,000 環境步評估一次：

- 決定性擺放 1 次；
- 抽樣擺放 32 次。

記錄平均總分、成功率和決定性擺法的快速成本。橫軸是環境步數，另外附一張以時間為橫軸的版本。3 個 seed 畫平均線和最大最小範圍。

**E2 最終決定性擺放。** 用訓練結束時的模型（不挑中途最好的 checkpoint，避免拿測試結果做選擇），每步選最好的格子擺一次。直接和格點 Greedy 比（RQ1）。

**E3 同預算曲線（RQ2）。** K = B ∈ {1, 4, 16, 64, 256, 1024}，每種方法在預算 K 下找到的最佳快速成本：

- 隨機 best-of-K（重複 3 次）；
- 成本 beam；
- PPO 抽樣 best-of-K；
- DQN Boltzmann best-of-K；
- DQN Q 值 beam；
- PPO 機率 beam（選做）。

有隨機性的方法用評估 seed 1000、1001、1002 各跑一次。

**E4 總預算帳（回應 RL vs SA 爭議）。** 列出每種方法「從零開始到得到結果」總共評估了幾個完整擺法，並分開列出兩種角度：

- 只看訓練後：例如 DQN beam B = 64 只用了 64 次評估；
- 連訓練一起算：例如 500,000 步約等於 38,000 局，再加上 64 次評估。

和 PF22 SA 的 30,000 次評估比較。兩個角度的結論都要寫。

**E5 RL → SA（RQ3）。** 第 7 節。

**E6 提示的影響（RQ4）。** 對 PPO、DQN 分別比較 H = 0 和 H = 1 的 E1、E2、E3。

**E7 450 晶片（選做，【待群組】）。** 重複主要設定，重點看成功率。

### 9.3 統計方式

> **依據**：[45] seed 數量與變異對結論的影響；[46] seed 很少時的報告方式。

- 每個設定訓練 3 個 seed（0、1、2），報告平均 ± 標準差，也列出每個 seed 的數字。
- 樣本只有 3 個，不做顯著性檢定。只有「3 個 seed 全都比對手好」時才寫「較好」，否則寫「差不多」或「不一致」。

### 9.4 要產出的圖表

> **依據**：[45][46] 結果呈現方式。

1. 學習曲線：PPO vs DQN，H = 0 / 1（E1）。
2. 同預算曲線：橫軸 K（對數），縱軸最佳快速成本（E3）。
3. 最終結果表：所有方法的快速成本、完整成本、成功率、合法性、時間、評估次數。
4. 擺放圖：DQN beam、PPO、成本 beam、PF22 SA 的最佳擺法並排。
5. SA 收斂曲線：不同起點（E5）。
6. 成本分項長條圖：說明快速成本和完整成本的取捨。

---

## 10. 實驗矩陣與運算預算

### 10.1 試跑（正式實驗前必做）

> **依據**：[45] 調參和測試要用不同的 seed；[15] 超參數敏感度。

| 編號 | 內容 | 通過條件 / 產出 |
|---|---|---|
| P0 | `pytest experiments/tests` | 全部通過 |
| P1 | PPO、DQN 各跑 50,000 步（H = 1，seed 100） | 量出每秒步數，決定正式的總步數和通道寬度 c |
| P2 | PPO 跑 200,000 步（H = 1，seed 100） | 決定性擺法的快速成本 < 247（比隨機平均好 1σ），且仍在下降 |
| P3 | DQN 同 P2 | 同上；並選定 Boltzmann 的 τ |
| P4 | 學習率小範圍調整（選做）：PPO {3e-4, 1e-4}、DQN {1e-4, 3e-5}，seed 100 | 選定後固定 |

試跑和調參只用 seed 100，正式結果用 seed 0、1、2，避免在測試用的 seed 上調參。

**總步數的決定規則**：PPO 和 DQN 用相同的環境步數。選「讓較慢的那個演算法單次訓練 ≤ 75 分鐘」的最大值，上限 500,000 步。DQN 每一步要做的網路計算大約是 PPO 的 3 倍，所以通常由 DQN 決定。

### 10.2 正式實驗（S = 1000）

> **依據**：[45] 每個設定跑多個 seed。

| 組別 | 演算法 | H | seeds | 次數 | 優先度 |
|---|---|---|---|---:|---|
| R1 | DQN | 1 | 0, 1, 2 | 3 | 第一 |
| R2 | PPO | 1 | 0, 1, 2 | 3 | 第一 |
| R3 | DQN | 0 | 0, 1, 2 | 3 | 第二 |
| R4 | PPO | 0 | 0, 1, 2 | 3 | 第二 |
| — | beam search 與對照組（E3） | — | — | 只需推論 | 第一 |
| — | RL → SA（E5） | — | — | 每次 SA 約 3.5 秒 | 第一 |
| R5 | 450 晶片重複 R1、R2 | 1 | 0, 1, 2 | 6 | 第三（選做） |

12 次訓練，每次 ≤ 75 分鐘，最多約 15 小時，可以兩個一起跑、過夜跑。時間不夠時依優先度砍。

---

## 11. 重現指南

### 11.1 軟體環境

> **依據**：[29] SB3 的版本與介面。

- Python 3.12（macOS arm64 上測過）。
- 主要套件版本：numpy 2.5.5、torch 2.15.0、gymnasium 1.4.0、stable-baselines3 2.9.2、sb3-contrib 2.9.2、matplotlib 3.11.2、pytest 9.2.0（見 `requirements.txt`）。
- PF22 程式：submodule `third_party/PF22_GNN_CPU`，commit `f35bdb4`。

```bash
git clone --recursive https://github.com/seastar0687/pf22-macro-rl.git
cd pf22-macro-rl
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest experiments/tests -q
python experiments/baseline_check.py | tee experiments/results/baseline_check/log.txt
```

### 11.2 Seed 規則

> **依據**：[47] PyTorch 的可重現性說明；[45] seed 對結果的影響。

| 用途 | seed |
|---|---|
| 正式訓練 | 0, 1, 2 |
| 試跑與調參 | 100 |
| 評估時的抽樣 | 1000, 1001, 1002 |
| 隨機 baseline | `np.random.default_rng([seed, i])`，seed = 0 |
| SA | 0, 1, 2（Python `random`，由 PF22 程式設定） |

訓練開始時設定 `random.seed`、`np.random.seed`、`torch.manual_seed` 和 SB3 的 `set_random_seed`。環境本身沒有隨機性。CPU 上的結果可以重現；MPS 上可能有微小差異，設定檔要記錄用的裝置。

### 11.3 程式結構（規格；已存在的標「已完成」）

```
experiments/
  macro_rl/
    core.py          已完成：格點問題、mask、部分成本、提示
    env.py           已完成：環境（待加 min_spacing 參數）
    gym_env.py       已完成：Gymnasium 介面
    networks.py      第 3 節的 backbone 與兩個頭
    ppo.py           第 4 節的 MaskablePPO policy 類別
    dqn.py           第 5 節的 masked Double + Dueling DQN
    search.py        第 6 節的 beam search 與所有對照組
    evaluate.py      第 9 節的評估流程
  baseline_check.py  已完成
  train_ppo.py       python experiments/train_ppo.py --chip 1000 --hint 1 --seed 0 --steps 500000
  train_dqn.py       python experiments/train_dqn.py --chip 1000 --hint 1 --seed 0 --steps 500000
  run_search.py      python experiments/run_search.py --run <run_id> --budgets 1 4 16 64 256 1024
  run_sa_from_rl.py  python experiments/run_sa_from_rl.py --chip 1000 --sa-iters 3000 30000
  make_figures.py    產出第 9.4 節的圖表
  results/
    <實驗名>/<run_id>/
      config.json    所有參數、seed、裝置、套件版本、git commit
      progress.csv   E1 的學習曲線
      model.pt       最終模型
      eval.json      E2、E3 的結果
```

- `run_id` 格式：`{algo}_c{chip}_h{hint}_s{seed}`，例如 `dqn_c1000_h1_s0`。
- 檔名和指令是實作規格，實作時可以微調，但 `config.json` 必須記下所有會影響結果的設定。

---

## 12. 待群組決定的項目與預設值

| # | 問題 | 預設值（先照這個做） | 改的時候要動哪裡 |
|---|---|---|---|
| 1 | 間距規則 | RL 嚴格 10 µm；報告註明 baseline 違規 | `EnvConfig.min_spacing` |
| 2 | 晶片大小 | 1000 為主，450 選做 | `--chip` |
| 3 | 優化目標 | 只優化快速成本，完整成本只報告 | reward 定義 |
| 4 | baseline 與預算 | 隨機、格點 Greedy、成本 beam、PF22 Greedy、SA；GA、Tabu 待定；用 E4 的方式算預算 | 第 8、9 節 |
| 5 | 格點和順序 | 20 × 20，面積由大到小 | `EnvConfig.grid`、`area_order` |

另外一項待使用者確認：提示 H 的主設定（第 2.6 節）。

---

## 13. 時程（12/6 交投影片，12/11 上台）

| 日期 | 工作 |
|---|---|
| 12/2（三） | `networks.py`、`ppo.py`、`train_ppo.py`；試跑 P0–P2；開始寫 `dqn.py` |
| 12/3（四） | 完成 `dqn.py`、`train_dqn.py`；試跑 P3；晚上開始跑 R1、R2 |
| 12/4（五） | `search.py`、`evaluate.py`、`run_sa_from_rl.py`；跑 E2、E3、E5；晚上跑 R3、R4 |
| 12/5（六） | 整理結果、`make_figures.py`；選做 R5 |
| 12/6（日） | 交投影片 |

每段程式寫完都要經過 code review 和測試。特別要測：DQN 的四處 mask、Dueling 只對合法格子平均、beam search 在 B = 1 時等於決定性擺放、成本 beam 在 B = 1 時等於格點 Greedy。

---

## 14. 參考文獻

每一節標題下的「依據」編號對應下表。

1. PF22 technical report (2026-11-13, shared within the group) and code: SpeedTomy/PF22_GNN_CPU, commit `f35bdb4`. <https://github.com/SpeedTomy/PF22_GNN_CPU>
2. Baseline check report of this repository: [`REPORT.md`](../REPORT.md).
3. A. Mirhoseini, A. Goldie, et al., "A graph placement methodology for fast chip design," *Nature* 594, 207–212, 2021.
4. Y. Lai, Y. Mu, P. Luo, "MaskPlace: Fast Chip Placement via Reinforced Visual Representation Learning," NeurIPS 2022. arXiv:2211.13382.
5. Y. Shi, K. Xue, L. Song, C. Qian, "Macro Placement by Wire-Mask-Guided Black-Box Optimization," NeurIPS 2023. arXiv:2306.16844.
6. Z. Geng et al., "Reinforcement Learning within Tree Search for Fast Macro Placement," ICML 2024 (PMLR 235).
7. C.-K. Cheng, A. B. Kahng, S. Kundu, Y. Wang, Z. Wang, "Assessment of Reinforcement Learning for Macro Placement," ISPD 2023. arXiv:2302.11014.
8. A. B. Kahng, J. Lienig, I. L. Markov, J. Hu, *VLSI Physical Design: From Graph Partitioning to Timing Closure*, Springer, 2011.
9. P. Spindler, F. M. Johannes, "Fast and Accurate Routing Demand Estimation for Efficient Routability-driven Placement," DATE 2007.
10. R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.
11. A. Y. Ng, D. Harada, S. Russell, "Policy invariance under reward transformations: Theory and application to reward shaping," ICML 1999.
12. S. Huang, S. Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms," FLAIRS 2022. arXiv:2006.14171.
13. A. Kanervisto, C. Scheller, V. Hautamäki, "Action Space Shaping in Deep Reinforcement Learning," IEEE Conference on Games 2020.
14. L. Engstrom et al., "Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO," ICLR 2020.
15. M. Andrychowicz et al., "What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale Study," ICLR 2021.
16. D. Silver et al., "Mastering the game of Go with deep neural networks and tree search," *Nature* 529, 2016.
17. D. Silver et al., "Mastering the game of Go without human knowledge," *Nature* 550, 2017.
18. D. J. Wu, "Accelerating Self-Play Learning in Go," arXiv:1902.10565, 2019.
19. J. Long, E. Shelhamer, T. Darrell, "Fully Convolutional Networks for Semantic Segmentation," CVPR 2015.
20. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016.
21. R. Liu et al., "An intriguing failing of convolutional neural networks and the CoordConv solution," NeurIPS 2018.
22. A. M. Saxe, J. L. McClelland, S. Ganguli, "Exact solutions to the nonlinear dynamics of learning in deep linear neural networks," ICLR 2014.
23. R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning," *Machine Learning* 8, 1992.
24. R. S. Sutton, D. McAllester, S. Singh, Y. Mansour, "Policy Gradient Methods for Reinforcement Learning with Function Approximation," NeurIPS 1999.
25. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, "High-Dimensional Continuous Control Using Generalized Advantage Estimation," ICLR 2016.
26. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
27. V. Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning," ICML 2016.
28. S. Huang, R. F. J. Dossa, A. Raffin, A. Kanervisto, W. Wang, "The 37 Implementation Details of Proximal Policy Optimization," ICLR Blog Track, 2022.
29. A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations," *JMLR* 22, 2021.
30. C. J. C. H. Watkins, P. Dayan, "Q-learning," *Machine Learning* 8, 1992.
31. L.-J. Lin, "Self-improving reactive agents based on reinforcement learning, planning and teaching," *Machine Learning* 8, 1992.
32. V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature* 518, 2015.
33. H. van Hasselt, A. Guez, D. Silver, "Deep Reinforcement Learning with Double Q-learning," AAAI 2016.
34. Z. Wang et al., "Dueling Network Architectures for Deep Reinforcement Learning," ICML 2016.
35. D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," ICLR 2015.
36. T. Zahavy, M. Haroush, N. Merlis, D. J. Mankowitz, S. Mannor, "Learn What Not to Learn: Action Elimination with Deep Reinforcement Learning," NeurIPS 2018.
37. M. Hessel et al., "Rainbow: Combining Improvements in Deep Reinforcement Learning," AAAI 2018.
38. T. Schaul, J. Quan, I. Antonoglou, D. Silver, "Prioritized Experience Replay," ICLR 2016.
39. O. Vinyals, M. Fortunato, N. Jaitly, "Pointer Networks," NeurIPS 2015.
40. C. K. Joshi, T. Laurent, X. Bresson, "An Efficient Graph Convolutional Network Technique for the Travelling Salesman Problem," arXiv:1906.01227, 2019.
41. W. Kool, H. van Hoof, M. Welling, "Attention, Learn to Solve Routing Problems!," ICLR 2019.
42. S. Kirkpatrick, C. D. Gelatt, M. P. Vecchi, "Optimization by Simulated Annealing," *Science* 220, 1983.
43. C. Sechen, A. Sangiovanni-Vincentelli, "The TimberWolf Placement and Routing Package," *IEEE Journal of Solid-State Circuits* 20, 1985.
44. Y. Bengio, A. Lodi, A. Prouvost, "Machine learning for combinatorial optimization: A methodological tour d'horizon," *European Journal of Operational Research* 290, 2021.
45. P. Henderson et al., "Deep Reinforcement Learning that Matters," AAAI 2018.
46. R. Agarwal et al., "Deep Reinforcement Learning at the Edge of the Statistical Precipice," NeurIPS 2021.
47. PyTorch documentation, "Reproducibility." <https://pytorch.org/docs/stable/notes/randomness.html>

> 註：[3] 和 [4] 使用 PPO 的依據是間接的：[3] 的論文引用了 PPO，[4] 的官方程式用 `PPO2.py` 訓練。AlphaGo 輸入特徵的完整清單在 [16] 的 Extended Data Table 2，引用具體特徵前要再核對。

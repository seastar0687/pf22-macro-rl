# Research plan: macro placement on the PF22 CPU with DQN (plus Q-value search) and PPO

[中文版](research_plan_zh.md) · English version

- Version: draft v0.1 (2026-12-01)
- Status: the direction is set (DQN as the main method, plus two extensions: "Q-value beam search" and "RL result as the SA starting point"). Items marked **[group to decide]** are settings still waiting for the group's confirmation; a default is given for each.
- Code: <https://github.com/seastar0687/pf22-macro-rl>. The original PF22 code is pinned as a submodule at `SpeedTomy/PF22_GNN_CPU@f35bdb4`; this plan does not modify it.
- Goal of this document: anyone, human or AI agent, should be able to reproduce every experiment from this document and the repo alone. Every number here matches a setting in the code. Section 2 is already implemented; the code for the other sections is not written yet, so those sections serve as the implementation spec.

---

## 0. One-page summary

> **Basis**: [3] Google's RL placement (the mainstream uses PPO); [4] MaskPlace, the source of our environment design; [6] EfficientPlace, RL plus tree search; [7] the fair-comparison debate between RL and SA; [1] PF22 code and report.

**The problem.** A CPU chip holds 13 large functional blocks (macros), such as caches, ALUs and the memory controller. We have to decide where each block goes so that the wires between blocks are short, critical wires are even shorter, and each block sits near its preferred region, while blocks must not overlap, must stay inside the chip, and must be at least 10 µm apart.

**Approach.** We formulate "place the macros one by one" as a reinforcement learning (RL) problem. The chip is divided into a 20 × 20 grid; at each step the agent picks a cell for the current macro, and 13 steps complete a placement. We compare two RL algorithms:

- **DQN (main method)**: learns a "Q-value" for every cell, i.e. "how many points we end up with if we place here and play well afterwards". Most chip-placement papers use PPO; DQN is rare.
- **PPO (reference)**: directly learns "the probability of choosing each cell". This is the mainstream approach, from Google 2021 to MaskPlace 2022.

Plus two extensions:

- **A. Q-value-guided beam search**: instead of taking only the cell with the highest Q, keep the B most promising partial placements, extend them all, and return the best one at the end.
- **B. RL result as the SA starting point**: PF22's simulated annealing (SA) starts from the Greedy placement. We start it from the RL placement instead and check whether it ends better or converges faster. This addresses the debate raised by Cheng, Kahng et al. (ISPD 2023) that RL does not beat SA in a fair comparison.

**Research questions.**

| ID | Question |
|---|---|
| RQ1 | Can DQN and PPO learn placements better than "random placement under the same rules" and a "grid Greedy that only looks one step ahead"? Which of the two is better? |
| RQ2 | Under the same evaluation budget, how much better is DQN's Q-value beam search than random search, a non-learned cost beam search, and PPO sampling? |
| RQ3 | When RL placements are used as SA starting points, do the final results and convergence speed beat starting from Greedy? |
| RQ4 | How much does giving the agent a "wire hint" layer (MaskPlace's wire mask) affect each algorithm? |

**Positioning (to be stated honestly in the presentation).** The environment design follows MaskPlace (NeurIPS 2022): a CNN reading grid images, a per-step reward, a legal-position map and a wire hint map. Our contributions are: (1) the first RL study on the PF22 benchmark; (2) applying DQN correctly to a placement problem where the set of legal actions keeps changing, and comparing it head-to-head with PPO; (3) Q-value beam search; (4) a fair-budget comparison with SA, plus an attempt to make RL and SA work together.

---

## 1. Problem and data

### 1.1 Data

> **Basis**: [1] data files and loader.

The data is PF22's synthetic CPU design `cpu_macro_13` (`third_party/PF22_GNN_CPU/code_python_macro/macro_placement_project/data/`), loaded with the original `load_design_from_csv`.

- 13 macros, total area 101,950 µm².
- 40 nets, each connecting exactly two macros (38 distinct macro pairs; 2 pairs have two nets). Each net has a `weight` (1.68–6.12) and a `criticality` (1.0–2.5).
- The chip is a square with side `S`:
  - **main experiments: S = 1000 µm** (PF22 default, 10.2% utilisation);
  - **extension: S = 450 µm** (50.3% utilisation) **[group to decide]**.

The table below is the fixed placement order (area descending, name as tie-break), i.e. the order in which RL places macros in every episode. Preferred regions are (x1, y1, x2, y2) for S = 1000 and scale proportionally with the chip size.

| Order k | Name | Type | W × H (µm) | Nets | Preferred region (S=1000) |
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

### 1.2 Legality (hard constraints)

> **Basis**: [1] the distance definition in `spacing_cost`; [2] measured spacing violations of Greedy and SA; [12] enforcing constraints with an action mask.

A placement is legal when all of these hold:

1. every macro lies entirely inside the chip;
2. no two macros overlap;
3. every pair of macros is at least 10 µm apart **[group to decide: may be relaxed to 0, i.e. only overlap forbidden]**. The rectangle distance is the same as in PF22's `spacing_cost`: `dist = hypot(dx, dy)`, where `dx` and `dy` are the gaps between the two rectangles along x and y (0 when they overlap).

RL enforces all three through the action mask, so every completed RL placement is legal. PF22's Greedy and SA treat rule 3 only as a very light penalty, and in practice both violate it (see `REPORT.md`).

### 1.3 Cost function (lower is better)

> **Basis**: [1] cost formulas and weights (`model/costs.py`, `model/rules.py`); [8] HPWL and timing as standard placement objectives; [9] the RUDY congestion estimate; [2] measured 75–94% congestion share of the full cost.

Everything uses PF22's `CostFunction` with the weights in `DEFAULT_COST_WEIGHTS` (`model/rules.py`). Let (cx, cy) be a macro's centre.

**Fast cost (the RL objective and the main evaluation metric)**

$$C_{\text{fast}} = 1\cdot\text{HPWL} + 4\cdot\text{Timing} + 150\cdot\text{Zone}$$

- **HPWL (wirelength)**: for each net, the Manhattan distance between the two centres, normalised by `S + S`, times the net weight, summed:
  $\text{HPWL} = \sum_{\text{net}} w \cdot d,\quad d = (|cx_a - cx_b| + |cy_a - cy_b|) / (2S)$
- **Timing (timing proxy)**: $\sum_{\text{net}} \text{crit}\cdot w \cdot d^2$, so critical, long nets are penalised more.
- **Zone (region penalty)**, the sum of two parts:
  - preferred region: with `dz` the distance from the centre to the preferred region (0 inside), the penalty is $(dz / \sqrt{2}S)^2$;
  - edge penalty: only for macros of type `io`, `clock` and `power` (IO_block, PLL, PMU). The part `over` by which the centre's distance to the nearest chip edge exceeds `0.2·S` is penalised as $(over / 0.2S)^2$.

For a legal placement the overlap, boundary and spacing penalties are all 0, so the fast cost equals the formula above.

**Full cost (reported only, never optimised)**

$$C_{\text{full}} = C_{\text{fast}} + 800\cdot\text{Congestion} + 500\cdot\text{Thermal}$$

Congestion uses a simplified RUDY estimate and thermal uses a power-density diffusion estimate, both computed by PF22's `CostFunction(fast_mode=False)`. The baseline check found that congestion makes up 75–94% of the full cost, so the full cost mainly rewards "spreading the macros apart". That is why we only optimise the fast cost **[group to confirm]**.

---

## 2. Environment (MDP)

> **Basis**: [10] definition of an MDP; [3][4] placement as a sequential decision of "one macro at a time, choosing a grid position".

> Everything in this section is implemented and tested: `experiments/macro_rl/core.py`, `env.py`, `gym_env.py`, with 27 tests in `experiments/tests/`.

### 2.1 How an episode runs

> **Basis**: [3][4] placing one macro at a time.

1. The chip is divided into n × n = 20 × 20 cells: 50 µm per cell when S = 1000, 22.5 µm when S = 450.
2. An episode has 13 steps. Step k (k = 0…12) places the macro with order k in table 1.1.
3. At each step the agent picks a cell as the current macro's **lower-left corner**.
4. The episode ends when all 13 macros are placed, or when the next macro has no legal cell left.

### 2.2 State

> **Basis**: [10] Markov state: the current state contains everything needed to determine the future.

The full state at step k is "the lower-left coordinates of the first k macros". Because the order is fixed, this determines everything: which macro comes next, which cells are still legal, and the current cost.

### 2.3 Action and mask

> **Basis**: [12] masking invalid actions in policy gradients; [13] an empirical comparison of action-space shaping, including masking; [4] MaskPlace's position mask.

- Action `a ∈ {0, …, 399}`. `row, col = divmod(a, 20)`; lower-left corner `x = col · S/20`, `y = row · S/20`. Row 0 is the bottom of the chip.
- **Action mask**: a boolean array of length 400 marking the cells where the current macro may go. A cell is legal when:
  - `x + w ≤ S` and `y + h ≤ S` (inside the chip);
  - its rectangle distance to every placed macro is ≥ `min_spacing` (default 10 µm; a distance ≥ 10 µm also rules out overlap).
  - Comparisons allow a floating-point tolerance of 1e-9.
- The environment's `action_masks()` returns this array. Choosing an illegal action raises an error, so the algorithm must only choose legal actions.

### 2.4 Transitions

> **Basis**: [10] deterministic transitions and episode termination.

Deterministic: place the current macro at the chosen position, move on to the next macro, and recompute the next macro's legal cells. If the next macro has no legal cell, the episode ends as a **failure**. The environment has no randomness.

### 2.5 Reward

> **Basis**: [11] potential-based reward shaping preserves the optimal policy; [4] per-step wirelength increase as the reward; [14][15] effect of reward scaling on PPO and related algorithms; [10] γ = 1 is valid for finite episodes; [2] source of μ and σ.

**Normalisation constants.** From 1,000 random placements under the same rules, take the fast cost of the successful ones and compute the mean μ and standard deviation σ (`experiments/baseline_check.py`; stored under `reward_norm` in `results/baseline_check/summary.json`):

| Chip | μ | σ | Samples |
|---|---:|---:|---:|
| 1000 | 336.33 | 88.84 | 1,000 |
| 450 | 342.54 | 74.20 | 567 |

Dividing by σ keeps rewards in the single digits, which is easier for the network to learn; subtracting μ gives a placement "as good as random" a total of 0.

**Per-step reward (`reward_mode="dense"`; both algorithms use this).** Let $C_k$ be the "partial fast cost" after placing the first k macros: HPWL and Timing only for nets whose two ends are both placed, plus the Zone of the placed macros. $C_0 = 0$.

$$r_k = -\frac{C_{k+1} - C_k}{\sigma} + \mathbf{1}[k = 12]\cdot\frac{\mu}{\sigma}$$

The total for a successful episode is

$$\sum_{k=0}^{12} r_k = \frac{\mu - C_{\text{fast}}}{\sigma}$$

- Every step's reward reflects "how much this step increased the cost", so it is a real signal.
- The extra μ/σ on the last step (3.79 on the 1000 chip) is a fixed completion bonus. Every successful episode gets the same amount, so it does not change which placement is better. Its role is to put successful totals around 0 and above, well away from the failure value of −10.
- This is potential-based reward shaping (Ng, Harada, Russell 1999) with potential $\Phi(s) = -C/\sigma$ and potential 0 at terminal states. Theory guarantees that this reward does not change the optimal policy and only speeds up learning. MaskPlace also uses the per-step wirelength increase as its reward.

**Failure (no room).** If, after placing macro k, macro k+1 has no legal cell, the reward of this step is set to $-10 - \sum_{j<k} r_j$, so a failed episode always totals **−10**. The worst successful random placements score about −4 to −5, so −10 is clearly worse.

**Reward only at the end (`reward_mode="terminal"`; reference only).** Rewards are 0 for the first 12 steps, and the last step gives $(\mu - C_{\text{fast}})/\sigma$. Failure is also −10.

**Discount factor γ = 1.** An episode has at most 13 steps, so no discounting is needed; γ = 1 also makes the total exactly match the cost formula above.

### 2.6 Observation (what the agent sees)

> **Basis**: [16] encoding the board as feature planes for a CNN; [4][5] position mask and wire mask; [18] hand-crafted input features speed up learning substantially; [17] the contrast without hand-crafted features (with large compute).

At each step the agent receives a dict:

**`grid`: float32 layers of shape (C, 20, 20), values in [0, 1].** The array is indexed `[channel, row, col]`.

| Layer | Content |
|---|---|
| 0–12 | If macro j is placed, the cells it covers (cells with covered area > 0 are 1); otherwise all 0 |
| 13 | Legal cells for the current macro (the action mask reshaped to 20 × 20) |
| 14 (optional) | **Wire hint**: how much the fast cost would increase if the current macro were placed in each cell, scaled to 0–1 (see below) |

- C = 14 without the hint and C = 15 with it.
- Because the order is fixed, layer j always represents the same macro, so the network can learn fixed relationships such as "layer 5 is connected to layers 0, 1 and 3".

**How the wire hint is computed (`wire_channel=True`).** For each cell a, compute the increase $\Delta(a)$ in the partial fast cost if the current macro k were placed there (only nets to already-placed macros, plus its own Zone). Min-max scale over the legal cells:

$$H(a) = \frac{\Delta(a) - \min_{\text{legal}}\Delta}{\max_{\text{legal}}\Delta - \min_{\text{legal}}\Delta}$$

Illegal cells get H = 1; if all legal cells have almost the same Δ (spread < 1e-12), legal cells are all set to 0. $\Delta(a)/\sigma$ is exactly the reward of choosing a at this step (up to a minus sign), so the hint amounts to "seeing the reward of every option before choosing". This is the same idea as MaskPlace's wire mask; MaskPlace only counts HPWL, while we use the whole fast cost.

**`vec`: a float32 vector of length 15.**

| Position | Content |
|---|---|
| 0–12 | One-hot of the current step |
| 13 | Current macro width / S |
| 14 | Current macro height / S |

Observation after the episode ends: after a success, the legal-cell layer and `vec` are all 0; after a failure, the legal-cell layer is all 0 and `vec` still points to the macro that could not be placed. Terminal states are never used to compute a target, so neither case affects learning.

**Experimental factor H (hint).** H = 0 gives no hint, H = 1 gives it. Both will be run (RQ4). **Which one is the main setting is not decided yet**: the default leaned towards no hint, and the current suggestion is to run H = 1 first because it is more likely to learn within the limited time.

### 2.7 Remaining environment change

> **Basis**: [1] `min_spacing` corresponds to PF22's `min_spacing_um`.

- Add a `min_spacing` parameter to `EnvConfig` (default 10.0) and pass it to `GridProblem`, so the "overlap only" version is just a setting.
- Everything else is done.

---

## 3. Shared neural network

PPO and DQN use the same network body (backbone); only the output heads differ.

### 3.1 Why a CNN

> **Basis**: [19] fully convolutional networks for per-cell (per-pixel) outputs; [4] treating placement as an image with a CNN; [16] reading a board with a CNN; [18] global pooling for global information.

- On a grid, whether a cell is good depends mainly on what is around it. A CNN slides the same filters over the whole image, so a rule like "near a connected macro is better" is learned once and applies at every position.
- Flattening the grid into 400 numbers and using a fully connected network (MLP) carries the same information, but the network does not know which cells are neighbours, so the same rule has to be learned separately at 400 positions. That is far less data-efficient.
- The output also keeps the 20 × 20 shape (fully convolutional output): the score of cell (row, col) is computed directly from the content around the same position in the input.
- A CNN only sees locally, so a "global pooling branch" adds global information. This is the approach used in KataGo (global pooling).

### 3.2 Input assembly

> **Basis**: [21] CoordConv: giving a CNN explicit coordinate channels.

Stack three things into one (C + 17, 20, 20) tensor:

1. the C layers of `grid` (14 or 15);
2. the 15 numbers of `vec`, each copied into a full 20 × 20 plane (so every cell knows "which step this is and how big the macro is");
3. 2 coordinate planes: at cell (row, col) the values are `(col + 0.5)/20` and `(row + 0.5)/20`. Preferred regions and edge penalties depend on absolute position, while a CNN only sees relative patterns, so coordinates are given explicitly (the CoordConv approach).

Input channels: 31 with H = 0, 32 with H = 1.

### 3.3 Architecture

> **Basis**: [20] residual blocks (ResNet); [18] the global pooling bias structure; [22] orthogonal initialisation; [28] the usual output-layer gains in PPO implementations (0.01, 1).

Channel width `c = 32` (may be raised to 64 if the pilot shows there is time; record it in the config file). No BatchNorm (the RL data distribution keeps shifting and BatchNorm tends to be unstable).

```
input x: (B, C+17, 20, 20)
stem:      Conv3x3(C+17 → c, padding=1) → ReLU
block 1:   ResBlock(c)
block 2:   ResBlock(c) → GlobalPoolBias(c)
block 3:   ResBlock(c)
block 4:   ResBlock(c) → GlobalPoolBias(c)
→ feature map F: (B, c, 20, 20)

ResBlock(c):        y = ReLU(x + Conv3x3(ReLU(Conv3x3(x))))      # both c→c, padding=1
GlobalPoolBias(c):  g = concat(mean_hw(x), max_hw(x))  # (B, 2c)
                    y = x + Linear(2c → c)(g)[:, :, None, None]  # add the global summary back to every cell

cell score head cell_head(F):  Conv1x1(c → c/2) → ReLU → Conv1x1(c/2 → 1) → flatten to (B, 400)
global head   global_head(F):  concat(mean_hw(F), max_hw(F)) → Linear(2c → 64) → ReLU → (B, 64)
```

- Maximum receptive field: the stem plus 8 conv layers of 3×3 lets a cell see a 19 × 19 neighbourhood directly, plus two rounds of global pooling.
- Parameters: about 90k with c = 32, about 340k with c = 64.
- Initialisation: orthogonal for hidden layers with gain √2; output-layer gains are given per algorithm.
- Device: MPS (Mac GPU). Measured on 2026-12-01 on an Apple M4: one forward+backward pass on a batch of 256 takes about 1.5–2.2 s on CPU and about 66 ms on MPS, so a 500,000-step PPO run would take about 5 hours on CPU. Reported runs therefore use MPS, and the config file records the device. CPU remains the reference for bit-exact reproduction and for tests.

How the two algorithms use the heads:

| | Cell score head (400 numbers) | Global head (64-d) |
|---|---|---|
| PPO | Policy logits (unnormalised score of choosing each cell) | Linear(64→1) gives the value V(s) |
| DQN (Dueling) | Advantage A(s, a) | Linear(64→1) gives the state value V(s) |

---

## 4. PPO

### 4.1 How PPO works

> **Basis**: [23] REINFORCE; [24] the policy gradient theorem; [27] actor-critic and entropy regularisation; [25] GAE; [26] PPO and the clipped objective; [12] effect of invalid-action masking on policy gradients.

**Policy.** The network outputs probabilities π(a | s), the probability of choosing cell a in state s. Illegal cells get a logit of minus infinity, so their probability is 0.

**Objective.** Adjust the network parameters θ to maximise the expected total reward of an episode.

**Intuition behind the policy gradient.** If a choice turned out better than expected, raise its probability; if worse, lower it. "How much better than expected" is the **advantage** A(s, a). The update direction is

$$\nabla_\theta J \approx \mathbb{E}\left[\nabla_\theta \log \pi_\theta(a\mid s)\cdot A(s,a)\right]$$

**Value network (critic).** To know what was "expected", we need another output V(s): the expected final total when starting from state s and following the current policy.

**GAE (how the advantage is estimated).** First compute the TD error of each step:

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

($V(s_{t+1}) = 0$ at the end of an episode.) It means "how much the actual reward of this step plus the expectation at the next step exceeds the original expectation". GAE accumulates the following δ values with weights:

$$\hat A_t = \sum_{l\ge 0} (\gamma\lambda)^l\,\delta_{t+l}$$

- λ = 1 equals "the actual total to the end of the episode minus V(s_t)": accurate but noisy.
- λ = 0 only looks one step ahead: stable but biased by an inaccurate V.
- λ = 0.95 sits in between. The value network's learning target is $\hat R_t = \hat A_t + V(s_t)$.

**Clipping (where PPO gets its name).** When the same batch of data is used for several updates, the new policy may drift too far from the old policy that collected the data, and the updates become unreliable. PPO computes the probability ratio

$$\rho_t = \pi_\theta(a_t\mid s_t)\,/\,\pi_{\text{old}}(a_t\mid s_t)$$

and limits it to [1 − ε, 1 + ε]:

$$L^{\text{clip}} = \mathbb{E}_t\left[\min\big(\rho_t \hat A_t,\ \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\right]$$

**Total loss** (to minimise):

$$L = -L^{\text{clip}} + c_v\,\mathbb{E}\big[(V_\theta(s_t) - \hat R_t)^2\big] - c_e\,\mathbb{E}\big[\mathcal H(\pi_\theta(\cdot\mid s_t))\big]$$

The last term is the entropy, which encourages the policy to stay somewhat random so it does not settle on one placement too early.

**One training round.**

1. Play a fixed number of steps in several environments with the current policy, recording (s, a, r, done, π_old(a|s), V(s)) at every step. When an episode ends, the environment restarts automatically and keeps collecting.
2. Compute $\hat A$ and $\hat R$ for every step with GAE; standardise $\hat A$ within each batch (subtract the mean, divide by the standard deviation).
3. Shuffle the batch, split it into minibatches, and update with the loss above for K passes.
4. Discard the batch (PPO is on-policy and can only use data collected by the current policy) and go back to step 1.

**Effect of the mask on PPO.** Probabilities, probability ratios and entropy are all computed over legal cells only. sb3-contrib's MaskablePPO records each step's mask during collection and applies the same mask during updates.

### 4.2 Our PPO design

> **Basis**: [29] Stable-Baselines3; [12] the masking method behind MaskablePPO; [26][29] defaults such as clip 0.2, λ 0.95 and learning rate 3e-4; [15][28] hyperparameters and implementation details (advantage standardisation, gradient clipping, shared body).

**Implementation.** Use `MaskablePPO` from sb3-contrib 2.9.2 with a custom policy class (subclassing `MaskableActorCriticPolicy`):

- features extractor = the network from section 3, outputting a 464-d vector that concatenates the 400 cell scores and the 64-d global features;
- `mlp_extractor` splits it into `latent_pi` (first 400 dims) and `latent_vf` (last 64 dims);
- `action_net` is replaced by the identity (the cell scores are the logits); `value_net = Linear(64 → 1)`;
- actor and critic share the same body (`share_features_extractor=True`);
- initialisation: gain 0.01 for the last layer of the cell score head (so sampling starts close to uniform), gain 1 for the value head.

**Hyperparameters (defaults):**

| Parameter | Value | Note |
|---|---|---|
| Parallel environments `n_envs` | 8 | `DummyVecEnv` |
| Steps per environment per round `n_steps` | 128 | 1,024 steps per round, about 79 episodes |
| Minibatch size `batch_size` | 256 | 4 minibatches per round |
| Passes per round `n_epochs` | 4 | |
| Learning rate | 3e-4, constant | Adam |
| γ / λ | 1.0 / 0.95 | |
| clip ε | 0.2 | |
| `ent_coef` c_e | 0.01 | |
| `vf_coef` c_v | 0.5 | |
| `max_grad_norm` | 0.5 | |
| Advantage standardisation | yes | |
| Total training steps | 500,000 environment steps (about 38,000 episodes) | confirmed after the pilot, see section 10 |
| Reward | dense, section 2.5 | |

**Placement (inference) modes.**

- **Deterministic**: at each step pick the legal cell with the highest probability.
- **Sampling**: at each step sample a legal cell from π(a | s) (temperature 1).
- **PPO beam search (control, optional)**: see section 6.4.

**Logged during training**: an evaluation every 25,000 steps (section 9.2, E1), saved to `progress.csv` along with checkpoints.

---

## 5. DQN

### 5.1 How DQN works

> **Basis**: [30] Q-learning; [10] the Bellman equation and ε-greedy; [32] DQN (replay, target network); [31] experience replay; [33] Double DQN; [34] the Dueling architecture.

**Q-value.** $Q(s, a)$ is "the total reward we end up with if we choose cell a in state s and then play optimally". Knowing Q, we can play directly: at each step choose the legal cell with the highest Q.

**Bellman equation.** The optimal Q satisfies

$$Q^*(s,a) = r + \gamma \max_{a'} Q^*(s', a')$$

(At the end of an episode the right-hand side is just r.) In words: the value of this step equals the reward of this step plus the value of the best choice in the next state.

**Q-learning.** Approximate Q with a network $Q_\theta$. For each experience (s, a, r, s'), move $Q_\theta(s, a)$ towards the target $y = r + \gamma \max_{a'} Q(s', a')$.

**DQN's two stabilising tricks (Mnih et al. 2015).**

1. **Replay buffer**: store experiences and learn from random batches. This breaks the correlation between consecutive steps and lets each experience be reused.
2. **Target network**: compute targets with a slowly updated copy $Q_{\bar\theta}$ of the network, refreshed from the main network only every so often. The target no longer jumps with every update of the main network, so learning is more stable.

**Double DQN (van Hasselt et al. 2016).** Using the same network to both "pick the maximum" and "estimate the maximum" systematically overestimates, because noisy cells are more likely to be picked. Instead, the main network picks and the target network estimates:

$$a^* = \arg\max_{a'} Q_\theta(s', a'),\qquad y = r + \gamma\, Q_{\bar\theta}(s', a^*)$$

**Dueling architecture (Wang et al. 2016).** Split Q into two parts:

- **V(s) (state value)**: how much this state is worth overall, independent of which cell is chosen;
- **A(s, a) (advantage)**: how much better choosing a is than "the average over all legal cells in this state".

$$Q(s,a) = V(s) + A(s,a) - \frac{1}{|\mathcal L(s)|}\sum_{a'\in\mathcal L(s)} A(s,a')$$

$\mathcal L(s)$ is the set of legal cells. Subtracting the mean gives V and A clear roles: V is responsible for how good the state is overall, and A only ranks the cells against each other. Many cells are about equally good; learning the state's quality once in V means a single update shifts the Q of every cell at once.

**Exploration: ε-greedy.** With probability ε choose a random legal cell; otherwise choose the legal cell with the highest Q. ε decreases from 1 to 0.05.

### 5.2 Our DQN design

> **Basis**: [36] eliminating invalid actions in DQN; [13] an empirical comparison of masking; [32] conventions for the Huber loss, update ratio and target sync; [35] Adam; [29] memory-saving replay storage (SB3's `optimize_memory_usage`); [37][38] extensions not used (n-step, PER, noisy nets).

SB3's DQN does not support action masks, so we write DQN ourselves (`experiments/macro_rl/dqn.py`, PyTorch). **The mask must be applied in the following four places**; missing any of them makes learning go wrong:

| Place | How |
|---|---|
| ① Exploration | the ε part samples uniformly from legal cells only |
| ② Action selection | set the Q of illegal cells to −∞ before taking the argmax |
| ③ Target | Double DQN's $a^*$ is chosen only among **the legal cells of s'**, so the replay buffer must store the mask of s' |
| ④ Dueling mean | average over legal cells only (A on illegal cells is meaningless) |

**Network.** The section 3 body: the cell score head outputs A(s, ·), the global head followed by Linear(64 → 1) outputs V(s), and they are combined with the Dueling formula above. Output-layer gain 1.

**Replay buffer.**

- Capacity 100,000 transitions.
- Each transition stores: observation, action, reward, done flag, and the legal cells of this step (needed for ④).
- s' and its mask are not stored separately: they are taken from "the next transition of the same environment" (the mask is layer 13 of that observation). The transition that ends an episode does not need s', because its target is just r.
- To save memory, `grid` is stored as uint8: the 0/1 layers as is, the hint layer multiplied by 255 and rounded (error ≤ 0.002). Each of the 8 environments uses its own segment of a ring buffer. Total memory is about 600 MB.

**Each training update:**

1. Sample 64 transitions (s, a, r, done, mask(s), s', mask(s')) uniformly from the buffer.
2. Compute Q on s' with the main network and take the argmax within mask(s') to get $a^*$; compute $Q_{\bar\theta}(s', a^*)$ with the target network.
3. Target $y = r + (1 - \text{done})\cdot Q_{\bar\theta}(s', a^*)$ (γ = 1); no gradient flows through y.
4. Loss = Huber (smooth L1, δ = 1) of [$Q_\theta(s, a) - y$], averaged over the 64 transitions.
5. Adam update; clip the gradient L2 norm to 10.
6. Every 1,000 updates, copy the main network into the target network.

**Collection and training schedule:**

```
initialise 8 environments, main network, target network, buffer
for each vector step t (each of the 8 environments takes one step):
    ε = linear from 1.0 to 0.05 over the first 30% of total steps, then fixed at 0.05
    each environment: with probability ε sample uniformly from legal cells, otherwise pick the legal cell with the highest Q
    store the 8 transitions in the buffer; finished environments restart automatically
    if the buffer holds ≥ 5,000 transitions: do 1 training update (steps 1–6 above)
```

That is one update of 64 samples for every 8 collected transitions, so each transition is learned from 8 times on average (the same ratio as Atari DQN).

**Hyperparameters (defaults):**

| Parameter | Value |
|---|---|
| Parallel environments | 8 |
| Buffer capacity | 100,000 transitions |
| Random steps before learning starts | 5,000 |
| Minibatch size | 64 |
| One update per 8 collected transitions | yes |
| Learning rate | 1e-4, constant (Adam) |
| γ | 1.0 |
| ε | 1.0 → 0.05, linear over the first 30% |
| Target network sync | hard copy every 1,000 updates |
| Loss | Huber, δ = 1 |
| Gradient clipping | L2 norm 10 |
| Total training steps | same as PPO (default 500,000 environment steps) |
| Reward | dense, section 2.5 |

No n-step returns, PER (prioritised replay) or noisy nets. These can be extensions if time allows.

**Placement (inference) modes.**

- **Deterministic**: at each step pick the legal cell with the highest Q.
- **Sampling (Boltzmann)**: at each step sample among legal cells in proportion to $\exp(Q(s,a)/\tau)$. τ is chosen from {0.02, 0.05, 0.1} during the pilot using the tuning-only seed (section 11.2), then fixed.
- **Q-value beam search**: section 6.

---

## 6. Extension A: Q-value-guided beam search

### 6.1 Idea

> **Basis**: [39][40] beam search with neural networks for combinatorial optimisation; [16] network plus search (AlphaGo); [6] RL plus tree search for placement.

Deterministic placement only follows the highest-Q cell at each step. If any step is misjudged, there is no way back. Beam search keeps the B partial placements that "currently look best" and extends them together:

- B = 1 is deterministic placement;
- a larger B searches more widely and costs more evaluations.

This follows the same line of thought as AlphaGo ("network plus search") and EfficientPlace (ICML 2024, "RL plus tree search"), but is much simpler. DQN already estimates "the final total after choosing this cell" for every cell, which makes it a natural ranking function for candidates.

### 6.2 Scoring

> **Basis**: [10] Q estimates the future return; adding the reward collected so far estimates the episode total.

At step k, the reward already collected on a beam is $G_k = \sum_{j<k} r_j = -C_k/\sigma$. For each legal cell a, the estimated "final total after choosing a" is

$$\text{score}(a) = G_k + Q_\theta(s_k, a)$$

All candidates at the same step estimate the same quantity, the episode total $(\mu - C_{\text{fast}})/\sigma$, so they can be compared across beams.

### 6.3 Algorithm

> **Basis**: [39][40] the standard beam search procedure.

```
beams = [empty board], G = 0
for k = 0 … 12:
    candidates = []
    for each beam:
        mask = legal cells for macro k on this beam
        if mask is all False: drop this beam (no room); continue
        Q = main_network(this beam's observation)      # all beams evaluated as one batch
        for each legal a: candidates.append((G_beam + Q[a], beam, a))
    if candidates is empty: report failure
    take the top B by score (ties broken by the smaller action index), place macro k on each,
    update G_beam += r_k; these become the new beams
return: the placement with the lowest fast cost among the B completed beams
```

- Because the placement order is fixed, children of different beams are always distinct, so no deduplication is needed.
- Budget accounting: 13 batched network passes (each with at most B states), and one fast-cost evaluation for each of the final B complete placements. **For comparisons the evaluation budget is "B complete placements"**, aligned with other methods' "evaluate K placements" (K = B).
- B ∈ {1, 4, 16, 64, 256, 1024}.

### 6.4 Controls (answering "is it the Q-values that help, or the search itself?")

> **Basis**: [41] "sample N times and keep the best" as a reference point; [7] fair comparison under equal budgets.

| Method | Score | Purpose |
|---|---|---|
| DQN Q-value beam | $G_k + Q(s_k, a)$ | main method |
| **Cost beam (no learning)** | $G_k + r_k(a)$, i.e. only the cost up to this step | same search, no learning. With B = 1 it is the "grid Greedy" |
| PPO probability beam (optional) | $\sum_j \log \pi(a_j\mid s_j)$ | the same search with PPO |
| Random best-of-B | place randomly B times, keep the best | no learning, no search |
| PPO sampling best-of-B | sample B placements from PPO, keep the best | the natural way to use PPO |
| DQN Boltzmann best-of-B | sample B placements from DQN, keep the best | separates "sampling" from "beam" |

---

## 7. Extension B: RL result as the SA starting point

### 7.1 Idea

> **Basis**: [42] simulated annealing; [43] SA for placement (TimberWolf); [7] the RL vs SA debate; [44] machine learning providing starting solutions for heuristics.

PF22's SA starts from the Greedy placement and makes 30,000 small changes in continuous coordinates. Cheng, Kahng et al. (ISPD 2023) showed that in a fair comparison SA does not lose to Google's RL. We test a different relationship: **RL does not compete with SA, it finds a better starting point for SA**. RL is good at quickly producing a placement that is good overall; SA is good at fine-tuning in continuous coordinates.

### 7.2 Procedure

> **Basis**: [1] PF22's SA implementation and parameters.

SA always uses PF22's original `algorithms/simulated_annealing.optimize`:

- optimising the fast cost (`CostFunction(fast_mode=True)`);
- initial temperature 10, final temperature 0.05, geometric cooling;
- move size shrinking geometrically from 80 µm to 5 µm (× 0.45 on the 450 chip);
- each step swaps two macros with probability 15%, otherwise moves one macro at random;
- `history_every = 500`, recording how the best cost evolves with the number of steps.

Starting points (S = 1000; each start runs SA seeds 0, 1, 2):

| Start | How it is produced | Runs |
|---|---|---|
| S1 PF22 Greedy | `zone_greedy_placement` (existing baseline) | 3 |
| S2 DQN | best placement from DQN beam search (B = 64) for each training seed | 3 × 3 = 9 |
| S3 PPO | PPO sampling best-of-64 for each training seed | 9 |
| S4 random (control) | best of 64 random placements, 3 draws | 9 |
| S5 cost beam (control) | non-learned cost beam, B = 64 | 3 |

- S4 and S5 separate "the RL start helps" from "any decent start helps".
- SA is run with two budgets: **3,000 and 30,000 steps**. A good start should matter more when the SA budget is small.

### 7.3 What is recorded

> **Basis**: [2] measured spacing violations of SA results.

- SA's final fast cost, full cost, whether spacing is violated, and the minimum spacing.
- The best-cost curve over SA steps (history).
- "Steps needed to reach the mean final cost of SA started from Greedy".

Note: SA's moves break the 10 µm spacing (section 1.2), so SA results must be labelled with their legality and cannot be listed on the same footing as legal RL placements.

---

## 8. Baselines

> **Basis**: [1][2] PF22's Greedy, SA, GA, Tabu and the baseline check; [41] the best-of-random-samples reference.

| Method | Setting | Legality |
|---|---|---|
| Random grid placement | at each step sample uniformly from legal cells; sample i uses `np.random.default_rng([seed, i])`; best-of-K | legal |
| Grid Greedy | at each step pick the legal cell with the smallest fast-cost increase (= cost beam, B = 1) | legal |
| Cost beam | section 6.4, B ∈ {4…1024} | legal |
| PF22 Greedy | the original `zone_greedy_placement` | no overlap, violates spacing |
| PF22 SA | from Greedy, 30,000 steps, seeds 0/1/2 | no overlap, violates spacing |
| PF22 GA, Tabu | **[group to decide]** whether to include; if included, use the original default parameters with 3 seeds | to be measured |

The first four need no training. The PF22 Greedy and SA numbers are already in `results/baseline_check/`.

---

## 9. Evaluation

### 9.1 Metrics

> **Basis**: [1] cost terms; [7] reporting both runtime and number of evaluations.

| Metric | Description |
|---|---|
| **Fast cost** (primary) | lower is better; computed only for completed placements |
| Success rate | share of episodes that place all 13 macros; expected near 100% on the 1000 chip, an important metric on the 450 chip |
| Return | (μ − C)/σ on success, −10 on failure |
| Full cost and its terms | HPWL, Timing, Zone, congestion, thermal; reported only |
| Legality | overlap, out of bounds, minimum spacing |
| Time | training time, time per placement |
| Number of evaluations | how many complete placements had their cost computed (episodes during training count too) |

### 9.2 Evaluation protocol

> **Basis**: [45] reporting learning curves over multiple seeds; [41] best-of-K; [7] budget comparison including training cost.

**E1 Learning curves.** Evaluate every 25,000 environment steps during training:

- 1 deterministic placement;
- 32 sampled placements.

Record the mean return, the success rate and the fast cost of the deterministic placement. The x-axis is environment steps; a second version uses wall-clock time. For 3 seeds, plot the mean line and the min–max range.

**E2 Final deterministic placement.** Use the model at the end of training (not the best intermediate checkpoint, to avoid selecting on test results) and place once, choosing the best cell at each step. Compare directly with grid Greedy (RQ1).

**E3 Equal-budget curves (RQ2).** For K = B ∈ {1, 4, 16, 64, 256, 1024}, the best fast cost each method finds within budget K:

- random best-of-K (repeated 3 times);
- cost beam;
- PPO sampling best-of-K;
- DQN Boltzmann best-of-K;
- DQN Q-value beam;
- PPO probability beam (optional).

Stochastic methods are run once with each of the evaluation seeds 1000, 1001, 1002.

**E4 Total budget accounting (addressing the RL vs SA debate).** For each method, list how many complete placements were evaluated "from scratch to the result", from two angles:

- after training only: e.g. DQN beam with B = 64 uses only 64 evaluations;
- including training: e.g. 500,000 steps is about 38,000 episodes, plus 64 evaluations.

Compare with PF22 SA's 30,000 evaluations. Report the conclusions from both angles.

**E5 RL → SA (RQ3).** Section 7.

**E6 Effect of the hint (RQ4).** For PPO and DQN separately, compare H = 0 and H = 1 on E1, E2 and E3.

**E7 450 chip (optional, [group to decide]).** Repeat the main settings, focusing on the success rate.

### 9.3 Statistics

> **Basis**: [45] how the number of seeds and variance affect conclusions; [46] reporting with few seeds.

- Train 3 seeds (0, 1, 2) per setting; report mean ± standard deviation and list each seed's numbers.
- With only 3 samples, no significance tests. Write "better" only when all 3 seeds beat the competitor; otherwise write "similar" or "inconsistent".

### 9.4 Figures and tables to produce

> **Basis**: [45][46] how to present results.

1. Learning curves: PPO vs DQN, H = 0 / 1 (E1).
2. Equal-budget curves: K on the x-axis (log scale), best fast cost on the y-axis (E3).
3. Final results table: fast cost, full cost, success rate, legality, time and number of evaluations for every method.
4. Placement plots: the best placements of DQN beam, PPO, cost beam and PF22 SA side by side.
5. SA convergence curves for different starting points (E5).
6. Cost-term bar chart: explaining the trade-off between fast cost and full cost.

---

## 10. Experiment matrix and compute budget

### 10.1 Pilot runs (required before the main experiments)

> **Basis**: [45] use different seeds for tuning and testing; [15] hyperparameter sensitivity.

| ID | Content | Pass criterion / output |
|---|---|---|
| P0 | `pytest experiments/tests` | all pass |
| P1 | PPO and DQN, 50,000 steps each (H = 1, seed 100) | measure steps per second; decide the final total steps and channel width c |
| P2 | PPO, 200,000 steps (H = 1, seed 100) | deterministic placement fast cost < 247 (1σ better than the random mean) and still decreasing |
| P3 | DQN, same as P2 | as above; also choose the Boltzmann τ |
| P4 | small learning-rate sweep (optional): PPO {3e-4, 1e-4}, DQN {1e-4, 3e-5}, seed 100 | fix the chosen values |

Pilots and tuning use seed 100 only; final results use seeds 0, 1, 2, so nothing is tuned on the test seeds.

**Rule for the total number of steps**: PPO and DQN use the same number of environment steps. Pick the largest value such that one training run of the slower algorithm takes ≤ 75 minutes, capped at 500,000 steps. DQN does roughly 3 times as much network computation per step as PPO, so DQN usually sets the limit.

### 10.2 Main experiments (S = 1000)

> **Basis**: [45] multiple seeds per setting.

| Group | Algorithm | H | Seeds | Runs | Priority |
|---|---|---|---|---:|---|
| R1 | DQN | 1 | 0, 1, 2 | 3 | first |
| R2 | PPO | 1 | 0, 1, 2 | 3 | first |
| R3 | DQN | 0 | 0, 1, 2 | 3 | second |
| R4 | PPO | 0 | 0, 1, 2 | 3 | second |
| — | beam search and controls (E3) | — | — | inference only | first |
| — | RL → SA (E5) | — | — | about 3.5 s per SA run | first |
| R5 | 450 chip, repeat R1 and R2 | 1 | 0, 1, 2 | 6 | third (optional) |

12 training runs, each ≤ 75 minutes: at most about 15 hours, which can run two at a time and overnight. If time runs out, drop items by priority.

---

## 11. Reproduction guide

### 11.1 Software environment

> **Basis**: [29] SB3 versions and interfaces.

- Python 3.12 (tested on macOS arm64).
- Main package versions: numpy 2.5.5, torch 2.15.0, gymnasium 1.4.0, stable-baselines3 2.9.2, sb3-contrib 2.9.2, matplotlib 3.11.2, pytest 9.2.0 (see `requirements.txt`).
- PF22 code: submodule `third_party/PF22_GNN_CPU`, commit `f35bdb4`.

```bash
git clone --recursive https://github.com/seastar0687/pf22-macro-rl.git
cd pf22-macro-rl
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest experiments/tests -q
python experiments/baseline_check.py | tee experiments/results/baseline_check/log.txt
```

### 11.2 Seeds

> **Basis**: [47] PyTorch reproducibility notes; [45] the effect of seeds on results.

| Purpose | Seed |
|---|---|
| Final training | 0, 1, 2 |
| Pilots and tuning | 100 |
| Sampling during evaluation | 1000, 1001, 1002 |
| Random baseline | `np.random.default_rng([seed, i])`, seed = 0 |
| SA | 0, 1, 2 (Python `random`, set by the PF22 code) |

At the start of training, set `random.seed`, `np.random.seed`, `torch.manual_seed` and SB3's `set_random_seed`. The environment itself has no randomness. Results on CPU are reproducible; MPS may show tiny differences, and the config file must record the device used.

### 11.3 Code layout (spec; existing files are marked "done")

```
experiments/
  macro_rl/
    core.py          done: grid problem, mask, partial cost, hint
    env.py           done: environment (min_spacing parameter still to add)
    gym_env.py       done: Gymnasium wrapper
    networks.py      section 3 backbone and both heads
    ppo.py           section 4 MaskablePPO policy class
    dqn.py           section 5 masked Double + Dueling DQN
    search.py        section 6 beam search and all controls
    evaluate.py      section 9 evaluation protocol
  baseline_check.py  done
  train_ppo.py       python experiments/train_ppo.py --chip 1000 --hint 1 --seed 0 --steps 500000
  train_dqn.py       python experiments/train_dqn.py --chip 1000 --hint 1 --seed 0 --steps 500000
  run_search.py      python experiments/run_search.py --run <run_id> --budgets 1 4 16 64 256 1024
  run_sa_from_rl.py  python experiments/run_sa_from_rl.py --chip 1000 --sa-iters 3000 30000
  make_figures.py    produces the figures and tables in section 9.4
  results/
    <experiment>/<run_id>/
      config.json    all parameters, seeds, device, package versions, git commit
      progress.csv   E1 learning curve
      model.pt       final model
      eval.json      E2 and E3 results
```

- `run_id` format: `{algo}_c{chip}_h{hint}_s{seed}`, e.g. `dqn_c1000_h1_s0`.
- File names and commands are a spec and may be adjusted during implementation, but `config.json` must record every setting that affects the results.

---

## 12. Items for the group to decide, with defaults

| # | Question | Default (used until decided) | What to change |
|---|---|---|---|
| 1 | Spacing rule | RL strict at 10 µm; baseline violations reported | `EnvConfig.min_spacing` |
| 2 | Chip size | 1000 as the main setting, 450 optional | `--chip` |
| 3 | Objective | optimise the fast cost only; report the full cost | reward definition |
| 4 | Baselines and budget | random, grid Greedy, cost beam, PF22 Greedy, SA; GA and Tabu to be decided; budgets counted as in E4 | sections 8 and 9 |
| 5 | Grid and order | 20 × 20, area descending | `EnvConfig.grid`, `area_order` |

One more item to confirm: the main setting for the hint H (section 2.6).

---

## 13. Timeline (slides due 12/6, presentation 12/11)

| Date | Work |
|---|---|
| 12/2 (Wed) | `networks.py`, `ppo.py`, `train_ppo.py`; pilots P0–P2; start `dqn.py` |
| 12/3 (Thu) | finish `dqn.py`, `train_dqn.py`; pilot P3; start R1 and R2 in the evening |
| 12/4 (Fri) | `search.py`, `evaluate.py`, `run_sa_from_rl.py`; run E2, E3, E5; R3 and R4 in the evening |
| 12/5 (Sat) | organise results, `make_figures.py`; optional R5 |
| 12/6 (Sun) | slides due |

Every piece of code gets a code review and tests. In particular, test: the four mask placements in DQN, that the Dueling mean covers legal cells only, that beam search with B = 1 equals deterministic placement, and that the cost beam with B = 1 equals grid Greedy.

---

## 14. References

The numbers in each section's "Basis" line refer to this list.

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

> Note: the evidence that [3] and [4] use PPO is indirect: [3] cites the PPO paper, and [4]'s official code trains with `PPO2.py`. The full list of AlphaGo's input features is in Extended Data Table 2 of [16]; check it before citing specific features.

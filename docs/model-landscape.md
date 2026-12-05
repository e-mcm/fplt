# Model landscape: where our predictors sit

Status: explainer (2026-12-05). It compares the points models `fplt` runs or could run and shows how they connect. Numbers come from the model review ([`proposals/model-review-2026-12.md`](proposals/model-review-2026-12.md)) and the register ([`results.md`](results.md)). The architecture itself is in [`design.md`](design.md).

## 1. Two jobs, not one

A points model for FPL has two separate jobs:

1. **Get the mean right.** Expected points rank players for transfers and lineups. This is what RMSE measures.
2. **Get a coherent joint distribution.** Captaincy, haul odds, hits, chips and risk need the whole distribution of points. They also need to know how players' outcomes move together: a clean sheet pays every defender of one team at once.

Direct models are best at the first job. Only a structural simulator does the second. Most of the landscape below is one of those two kinds, or a way to combine them.

## 2. Three questions that place any model

| Question | Options |
|---|---|
| What is modelled? | **Points directly**, or the **structure** behind points (minutes, goals, assists, clean sheets, bonus, defensive contribution) combined by simulation |
| What comes out? | A **mean**; separate **event probabilities**; a **per-player distribution**; or **joint scenarios** across players |
| How does it learn? | Hand-specified **statistics**; trained **machine learning**; a **frozen** pretrained model; or **in-context** learning |

## 3. The models

| Model | Models | Output | Learner | Training | Status in `fplt` |
|---|---|---|---|---|---|
| Layered model (`dc_layered_*`) | Structure | Per-player distribution **and** joint scenarios | Statistical components plus Monte Carlo | Refit every gameweek | **Production** (`dc_layered_defcon_minutes_v1` from 2026-12-05) |
| LightGBM (`lgbm_direct_v2`) | Points directly, about 22 features | Mean only | Gradient-boosted trees | Refit every gameweek | Best point model on record |
| LightGBM probs (`lgbm_probs_v2`) | Points plus separate binary events | Mean plus P(played), P(60+), P(10+ points) | Separate GBM heads | Refit every gameweek | Challenger / shadow line |
| OpenFPL (`openfpl_v1`) | Points directly, about 228 features | Mean only | XGBoost and random-forest ensembles per position | Frozen (fitted on 2020-21 to 2023-24) | External benchmark, shadow line |
| Tabular foundation models (TabPFN, TabICL) | Whatever table they are given | TabPFN regression returns a predictive distribution | Transformer pretrained on synthetic tables | None: reads the training rows as context at prediction time | Not built |
| Deep learning | Either | Means, several events at once, or distributions | Feed-forward nets, sequence models, graph nets | Trained; needs a lot of data | Not built |

### 3.1 Layered model (production)

A structural simulator:
- **Team scoring.** Dixon-Coles team rates with a market clean-sheet blend give scoreline probabilities.
- **Minutes.** A minutes model gives P(play) and P(60+).
- **Involvement.** Each player's share of the team's goals and assists.
- **Other points.** Bonus, defensive contribution, saves and cards.
- **Monte Carlo.** About 10,000 joint match scenarios per fixture, turned into points per player (`mc_backend: native`).

Each simulated scoreline drives every player in that match at once. That is where the joint distribution comes from, and the planner's scenario objective, captaincy and `p_haul` use it.

**Strengths:**
- The pieces are interpretable.
- It handles double and blank gameweeks.
- Rule changes slot in structurally. Defensive contribution arrived in 2025-26; A6 then improved its minutes input.
- It extrapolates to promoted teams.

**Weakness:** errors in each component compound, so its mean lags a direct model's (RMSE 2.659 against LightGBM's 2.603 on 2024-25).

### 3.2 LightGBM

A discriminative model: it maps features straight to points, with an L2 loss, so it estimates the conditional mean.
- **Features:** about 22. Context (position, home, price, opponent), rolling form (points and minutes over 3/5/10 games, minutes variability, 5-game goals, assists, clean sheets, conceded, saves and bonus) and opponent strength.
- **Fitting:** refit every gameweek with 100 rounds.

**Why it wins on the mean:** it learns interactions and minutes risk implicitly, with no chain of components to compound errors.

**Limits:**
- No distribution and no joint scenarios.
- `lgbm_probs_v2` adds separate event heads (played, 60+, 10+ points). These are marginal probabilities, so it still can't say how players move together.

### 3.3 OpenFPL

Open-source ([github.com/daniegr/OpenFPL](https://github.com/daniegr/OpenFPL), [paper](https://arxiv.org/abs/2508.09992)). It is the same family as LightGBM, a direct regression on points with trees, but bigger:
- **Features:** about 228. Rolling player stats over 1/3/5/10/38 games (points, minutes, goals, assists, xG, xA, xG-buildup), team and opponent strength including Understat Deep and PPDA, home/away and price.
- **Ensembles:** one per position: GK, DEF, MID, FWD and AM. AM is the 2024-25 Assistant Manager player type; the sample data's AM row is a club manager.
- **Members:** 5 cross-validation folds, each keeping the best few XGBoost or random-forest models from a hyperparameter search ("K-best search"). The prediction is the median of all members.
- **Training:** fitted once on 2020-21 to 2023-24 and frozen. Never benchmark it on those seasons (AGENTS.md §6).

**For us:**
- **Accuracy:** RMSE 2.747 / 2.780 on 2024-25 / 2025-26 (LightGBM 2.603 / 2.681, production 2.659 / 2.738).
- **Bias:** it over-predicts by about 0.8 points on average (mean 2.91 against an actual 2.11). It is worst on players who don't play and best on haulers.
- **Degraded inputs:** we run it without Understat Deep/PPDA (those inputs are zero), and its availability inputs are being checked.

See [`openfpl.md`](openfpl.md) for setup.

### 3.4 Tabular foundation models

A transformer pretrained on millions of synthetic tables learns to do regression "in context":
- **How it predicts:** you pass training rows and test rows together, and it outputs predictions with no gradient training.
- **Upside:** TabPFN's regression output is a full predictive distribution.
- **Limits:**
  - The context size is limited. We have far more player-fixture rows than fit, so they would need subsampling.
  - Drift over seasons.
  - Inference cost.

They fill the same slot as LightGBM: a direct, discriminative tabular learner. The candidate uses are a direct model or a component (minutes). The case is weak while LightGBM is close to what the features allow (section 6).

### 3.5 Deep learning

- **Feed-forward nets on tabular data:** usually about as good as GBMs, rarely better.
- **Sequence models** (LSTM, Transformer) over each player's match history: they learn form dynamics without hand-built rolling features.
- **Graph nets** over player–team–opponent links.
- **Multi-task nets** that predict every event at once, with distributional heads (mixture density, ordinal points).

They need far more data than one season provides (tens of thousands of player-fixtures). In published FPL work they are typically on par with GBMs.

### 3.6 Other approaches

- **Bayesian hierarchical models** (Stan or PyMC style): the layered idea with full parameter uncertainty, and players shrunk towards their position or team.
- **Distributional boosting:** NGBoost, LightGBMLSS, quantile regression, or a classifier over points 0–20. This gives a direct model a per-player distribution, but not a joint one.
- **Betting markets:** anytime-scorer, clean-sheet and match-total odds are close to the best goal information there is. Production already blends market clean-sheet odds; see [`eval-protocol.md`](eval-protocol.md) §2.4.
- **Ensembles and stacking:** `forecast_combine` and `stacked_gbm` ([`design.md`](design.md) model table).
- **Benchmarks:** FPL's own `ep_next` and FPL Review (commercial). See [`benchmark-archives.md`](benchmark-archives.md).
- **Language models reading team news:** extracting injury and lineup signals adds information, not a better learner.

## 4. How they connect

```
          direct models (better means)                  structural simulator (joint scenarios)
  LightGBM ─┬─ OpenFPL ─┬─ TabPFN ─┬─ deep nets            Dixon-Coles → minutes → involvement → MC
            │           │          │                                   ▲
            ├── P(played) / P(60+) as the minutes component ───────────┤
            ├── mean as an anchor, keeping the simulated shape ────────┤
            └── stacked on the simulator's outputs ────────────────────┘
  Understat xG features (OpenFPL) ──► could enrich either side
```

| Link | Idea | State |
|---|---|---|
| Direct output as a component | Use LightGBM's P(played) / P(60+) as the simulator's minutes model | Measurement running (2026-12-05) |
| Anchoring | Move the simulator's mean to the direct model's mean | A1a improved the mean but broke the distribution (mean log score 1.49 → 2.95); a shape-preserving version is being built |
| Stacking | A GBM on the simulator's outputs | `stacked_residual_ab`: adds nothing over LightGBM alone |
| Distributional learners | Give direct models a per-player distribution | Not built; still no joint scenarios |
| Shared features | Understat xG and pressing stats for any model | Understat capture is blocked from GitHub Actions |

## 5. Why production is the simulator

LightGBM is more accurate per player. But the planner needs scenarios: who scores together, the chance of a haul, and the risk of a hit or a chip. So the production path keeps the simulator and borrows the direct models' strengths through the links in section 4.

## 6. Realistic ceiling

- **Points are mostly noise.** LightGBM explains about 18% of the variance.
- **LightGBM is near what the features allow.** It captures about 87% of the gain that knowing each player's true season average would bring.
- **The largest remaining pot is minutes.** Most of it is team news that isn't known at the deadline.
- **Expected gain:** about 1–2% RMSE from model changes.
- **Where to invest:** better inputs (lineup and injury signals, working availability inputs, Understat) beat a different learner. That is why tabular foundation models and deep learning rate as low expected value for now.

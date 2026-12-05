# Score model (Dixon–Coles) improvement programme

**Status:** proposal (2026-12-01). Decisions recorded 2026-12-01: the xG option (§2.2), the score-slot windows (§3.3) and the gate shape (§3.3). **Tracker:** none yet (issues to be cut from §5).
**Builds on:**
- `docs/design.md` §5.4 (`TeamScoreModel` row), §7.3 (component metrics);
- `docs/eval-protocol.md` (windows, written keeps, SPA/MCS budget);
- `fplt-experiments.md` (stages, sweeps, holdout re-test) and `model-improvement-toolkit.md` (component cache, two-stage screening, sweeps);
- `configs/experiments/proposals/score-protocol-dc-twoscale.yaml` (pending two-timescale sweep; renamed out of weekly `*-gwN-*` naming in #710).

## 0. Why

The score slot (team goals, clean sheets, scorelines) drives every goal, assist, clean-sheet and goals-conceded point in the layered model. We have several candidate improvements: a two-timescale fit, fitting on xG, a state-space model, better priors and lineup awareness. Recent score-slot levers came out small or null:
- the single-ξ half-life sweep was reverted at stage 1;
- mid-season covariates got `tune`;
- the history market prior got `drop`.

That pattern is what you'd expect when real effects are small and the measurement can't see them. So this proposal is as much about **how we compare score models** (§3) as about which models to build (§2).

## 1. Baseline: how `dixon_coles` is fit today

Code: `src/fplt/models/components/score/dixon_coles.py`. Production score node: `dixon_coles_cs_v1` inside `dc_layered_v4`, `refit: every_gw`.

| Step | What happens |
|---|---|
| Data | Every finished PL fixture visible in the PIT view, limited by `train_window.seasons_back` (default 4). Goals only: no xG, no other competitions. |
| Mean model | λ_home = attack_h · defence_a · HA, λ_away = attack_a · defence_h. HA multiplies the home side only. |
| Likelihood | Independent Poisson log-pmf for each side plus log τ (Dixon–Coles low-score correction on 0-0, 1-0, 0-1, 1-1). Each match weighted by `w = exp(-ξ · days)`, where `days` is measured back from the **latest finished match**. |
| Weights | ξ = 0.0065/day, a half-life of ≈107 **calendar** days, so the summer break counts as decay. At GW13 an August match weighs ≈0.5, last May ≈0.27, the start of last season ≈0.05, and two seasons back <0.01. Memory is effectively about one season, so `seasons_back: 4` hardly matters. Each team carries ≈20 matches of effective weight. |
| Optimiser | scipy L-BFGS-B over `2·n_teams` ratings plus HA and ρ (both MLE'd when `fit_home_advantage` / `fit_rho`), box bounds (0.2, 3.0), HA (0.8, 2.0), ρ (−0.5, 0.5). Until #598 there was no analytic gradient, so scipy finite-differenced ≈50 coordinates per step (≈0.2 s, ≈900 evaluations per fit on a 24-team / 1,900-match benchmark). Since #598 the closed-form gradient is supplied (`jac=True`): ≈18 evaluations, ~44× faster, same fit to ~1e-6. |
| Post-fit | Rescale so mean attack = 1, then shrink each team toward 1.0: `(n·r + k·1)/(n + k)`, with k = `new_team_prior_strength` (3) or `promoted_prior_strength` (8) for clubs absent from earlier seasons. |
| Predict | Optional rest/congestion/form multipliers (off in production), then the joint grid with τ, then `market_cs_strength = 0.5` blends clean-sheet margins toward market λ while keeping the joint's 1X2. |

**Known weaknesses** (each is a candidate in §2):
1. **Promoted teams start at league average.** A club with no visible PL fixture has no rating, and `_rates` falls back to 1.0/1.0, i.e. an average PL side. After it plays, the promoted shrink pulls it toward 1.0 as well, when promoted sides are usually well below average.
2. **The shrink uses raw match counts** (~150 over 4 seasons), not the effective weight (~20 matches). For established teams it does almost nothing. The twoscale docstring already flags this.
3. **Calendar-day decay** treats the summer as 90+ days of lost information, even though no matches are played and squads change in steps.
4. **Ratings ignore availability.** A side missing its main striker gets the same λ.
5. ~~**Finite-difference gradients** make each fit ~20–50× slower than it needs to be (§4).~~ Fixed by #598.

## 2. Candidate model changes

| # | Change | Status | Evidence | Cost |
|---|---|---|---|---|
| 2.1 | Two timescales: long memory for HA, ρ and long-run ratings; short memory for form | Built (`dixon_coles_twoscale`), sweep pending | Practitioner standard; Ley et al. (2019) tune the decay half-life as a key parameter | Run sweep |
| 2.2 | Fit on xG as well as goals | **Decided: blended target (A)**; source coverage to verify | Brechot & Flepp (2020); Wheatcroft (2020a, b); FiveThirtyEight SPI | S |
| 2.3 | State-space ratings (random walk, filtered) | New | Rue & Salvesen (2000); Owen (2011); Koopman & Lit (2015); Macrì-Demartino et al. (2025) | L |
| 2.4 | Promoted-team prior plus effective-weight shrink | New | Weakness 1–2 above | S |
| 2.5 | Lineup-aware strength (scale attack by available xG involvement) | New | Uses predicted XI and involvement shares already in the pipeline | M |
| 2.6 | Time-varying and/or team-specific HA | New | No-crowd 2020-21 HA ≈ 1; strongly argued in the literature | S |
| 2.7 | Count distribution (bivariate Poisson, negative binomial, copula) | Gated on a calibration check of total goals and draws | Mixed evidence; τ already fixes the low scores | M |
| 2.8 | Market odds as observations in the likelihood (not only predict-time blends) | New | The market is the strongest single signal; `history` prior was dropped as specified | M |
| 2.9 | Rating uncertainty into the Monte Carlo (draw ratings, not point λ) | New | Matters most for horizons 5–10; the state-space model provides it for free | M |

### 2.2 xG: which option

Three options were considered:

- **A. Blended target.** Fit the same DC mean model to `y = (1−α)·goals + α·xG` under a Poisson quasi-likelihood, with α a spec hyperparameter.
- **B. Pure xG.** Fit to xG alone.
- **C. Joint likelihood.** goals ~ Poisson(λ·f_team) and xG ~ Gamma with mean λ, sharing λ; the data decide the relative weight.

**What the literature says.**
- There is consistent evidence that chance-quality data predicts future performance better than goals:
  - xG beats recent results at predicting future performance (Brechot & Flepp 2020);
  - ratings fed by shots and shots on target beat goal-based ratings (Wheatcroft 2020a);
  - forecasting match statistics adds information (Wheatcroft 2020b);
  - an xG-based Elo beat goal-based Elo in a KU Leuven thesis (Coekaerts 2016).
- The best-known public club rating, FiveThirtyEight's SPI, used a **blend** of adjusted goals, shot-based xG, non-shot xG and raw goals, not xG alone.
- **I found no peer-reviewed head-to-head of A vs B vs C inside a Dixon–Coles framework.** The choice among them has to be settled on our own data.

**Decision (2026-12-01): A now, C later as part of 2.3.**

- **A nests both production and B.** α = 0 is today's model and α = 1 is pure xG, so a single α sweep answers both "does xG help?" and "how much?". Pure xG drops real, persistent finishing and goalkeeping effects (the best attacks over-perform xG for years), so we shouldn't assume α = 1.
- **A is exactly nested, so it's testable.** With the objective below, α = 0 gives the same argmax as today, so an equivalence test against `dixon_coles` is possible:

  ```
  NLL(θ) = −Σ_m w_m [ y_h log λ_h − λ_h + y_a log λ_a − λ_a + log τ(goals_h, goals_a; λ_h, λ_a, ρ) ]
  ```

  The Poisson quasi-likelihood differs from `poisson.logpmf` only by `−log y!`, which doesn't depend on θ. It's a consistent estimating equation for the mean even when `y` isn't integer (PPML), and **τ is always evaluated on actual goals**, so ρ still describes real scorelines.
- **C belongs in the state-space model.** C needs distributional assumptions on match xG and extra team-level finishing parameters. In the state-space model (2.3), xG becomes a natural second observation of the same latent strength, with its own noise variance. That's the right place for it, not a second static DC kind.
- **α and ξ interact.** xG is less noisy than goals, so the best memory with xG is probably shorter (the usual signal-to-noise and Kalman-gain argument). Sweep α × ξ, or α × `xi_team` on the twoscale kind, rather than α alone.

**Specification for A** (new opt-in param, e.g. `xg_target_blend`, default 0 so existing spec hashes are unchanged):
- **Sources.** Understat has been unavailable for an extended period, so we can't assume `understat_team_matches` is populated. Candidate sources, in order of preference:

  | Source | Seasons | Status | Notes |
  |---|---|---|---|
  | **Opta team xG** = sum of `player_fixture_stats.expected_goals` over a team's players in a fixture | 2022-23 onward (vaastav history + FPL API live capture) | Staged, captured every GW; no Understat dependency | Same source `involvement_xg` prefers. Excludes own goals (correct for a "chances created" target). xG against = the opponent's sum. Includes penalties. |
  | Understat `understat_team_matches.xg` | Up to 2014-15 onward, **if captured** | Tables never staged while the capture is down (#525); check row counts per season and `status/understat_unavailable.json` (`ops-runbook.md`) with `fplt team-xg-coverage` | Join `match_id` → `fixture_id` via (season, team_key, kickoff date). Includes penalties; no team npxG staged. |
  | Shots-based proxy from football-data E0 CSVs (`HS`/`AS`/`HST`/`AST`) | Many seasons back | In write-once raw only; **not staged** | Needs a new staged table + pandera schema with `available_at` (AGENTS.md §2). Proxy = a·SoT + b·(shots − SoT), coefficients fitted PIT on earlier seasons. Wheatcroft (2020a) supports shots carrying information beyond goals. |

  **v1 uses Opta team xG.** Understat is an optional secondary only if the coverage check shows complete seasons; a source must be complete per season, never mixed within one. The shots proxy is a follow-up, and only worth it if 2.2 shows a gain and we want the long-history window for it.
- **Penalties:** both xG sources include penalties (≈0.76 xG each). v1 accepts that; non-penalty xG plus a separate penalty rate is a follow-up.
- **PIT:** Opta xG on `player_fixture_stats` shares the result rows' `available_at` (kickoff + 3h for vaastav history; the `data_checked` capture for live FPL API rows), so it is never visible before the goals it sits beside.
- **Missing xG:** the row falls back to goals (effective α = 0) and is counted in a per-fit coverage stat. Coverage must be reported by season so a "win" can't come from coverage differences. Before 2022-23 every row falls back, which is harmless at today's decay: a fit at 2023-24 GW1 puts almost all its weight on 2022-23.
- **Coverage diagnostic first** (per the "hard investigation → utility" rule): per season, the share of PL fixtures with complete team xG from each source, and the agreement between sources where they overlap.
- **Scoring:** always against **actual** goals. xG is never a target in evaluation.
- **Window consequence:** with Opta only, 2.2 can't use the long-history development window in §3.3. See the xG row there.

### 2.3 State-space sketch

- **State:** log-attack and log-defence per team, each a random walk with variance σ²_w per day of active season. An extra jump σ²_s at each season boundary covers squad turnover, and optionally σ²_m at a manager change.
- **Observations:** goals (Poisson with the DC τ term), optionally xG (option C above).
- **Filtering:** an extended Kalman filter or Laplace-approximation filter, run sequentially through matches, which is O(matches) per pass. It replaces the ξ decay and the ad-hoc shrink: promoted teams enter with a prior mean and variance (2.4), and rating uncertainty feeds the MC (2.9).
- **Hyperparameters:** σ²_w, σ²_s, the initial variance and HA, chosen by maximising the filter's **one-step-ahead predictive log-likelihood** (prediction-error decomposition) on the development window. That is the out-of-sample score we would otherwise grid-search, so no outer sweep is needed beyond a sanity grid.
- **Literature:** Rue & Salvesen (2000) and Owen (2011) give Bayesian dynamic DC-type models. Koopman & Lit (2015) report a dynamic bivariate Poisson state-space model for the EPL that beat bookmaker odds out of sample. Macrì-Demartino, Egidi & Torelli (2025) report better predictive performance from weighted dynamic priors than from earlier dynamic formulations.

## 3. How to compare score models fairly

### 3.1 Metrics

- **Headline for score-slot screening: exact-scoreline log-loss** (the ignorance score). Wheatcroft (2021) argues against RPS for football and recommends the ignorance score. More importantly for us, the full joint is what the simulator consumes, and 1X2 RPS throws most of it away.
- **Also report:**
  - per-side goal-count log-loss;
  - CS Brier (FPL clean-sheet points);
  - total-goals RPS;
  - 1X2 RPS and log-loss, kept for continuity with past boards.
- Requires new score-slot metrics in `component_eval` (task "Add scoreline log-loss to score-slot metrics").
- **Calibration tables:** P(CS), P(0-0), total goals, and expected goals by decile.
- **Baselines on every board:** production DC, a no-skill Poisson, and market-implied `odds_poisson_v1` (prematch PIT, labelled), so "better than production" can be read against "how far from the market".

### 3.2 Horizons

Score at H = 1 (headline) and H = 4 and 8. State-space and decay changes differ most at longer leads, and the planner uses up to H = 10.

### 3.3 Windows and gate (decided 2026-12-01: departs from the `eval-protocol.md` §1.1 default map for score-slot levers)

A score-slot change that only needs fixture results can be screened far beyond the FPL-snapshot era. ~380 matches a season is too few to separate close team-strength models, so screen on many seasons:

| Role | Seasons | Use |
|---|---|---|
| Development | 2017-18 … 2022-23 (subject to data and `seasons_back` history; flag 2019-20 restart and 2020-21 no-crowd seasons in the slices) | Screening, α/ξ/σ² selection, response curves |
| Confirmation | 2023-24, 2024-25 | Written keep/drop on the score slot; no re-selection |
| Holdout | 2025-26 | Selected arm only (`fplt-experiments.md` §8 rule) |

**Exception: levers that need data only available recently** (e.g. 2.2 with Opta team xG from 2022-23). Use development 2023-24, confirmation 2024-25 and holdout 2025-26, with a disjoint GW split inside a season if more confirmation capacity is needed (`eval-protocol.md` §1). Expect lower power; the noise-floor run (§3.4) says how small an effect this window can confirm. If that's too coarse, the staged shots proxy (2.2) restores the long window.

**Gate.** Superiority on the score slot (scoreline log-loss headline, §3.1) on development and confirmation. Then the selected arm goes through the full layered pipeline on the confirmation seasons, with player RMSE on the decision-relevant pool and season points as a **non-inferiority** check, not a superiority gate. A score-model tweak can't move season points detectably, so the twoscale proposal's current primary gate (`season_points` on holdout) is to be replaced (§5 step 4).

These windows and this gate are now standing protocol: `eval-protocol.md` §1.2.

### 3.4 Statistics

- **Paired per-match differences** vs control, aggregated per GW (the per-GW paired series from #585), with block bootstrap or HAC intervals by GW.
- **Power first.** Before running a sweep, compute the noise floor: the SD of per-match paired log-loss differences between two near-identical arms (e.g. ξ ± 10%). Write the minimum detectable effect into the proposal YAML.
- **Multiple arms:** BH within a sweep at stage 1 (existing two-stage screening), holdout re-test of the selected arm only, and the shared SPA/MCS budget (`eval-protocol.md` §3).

### 3.5 Hyperparameter search

- Use the existing `SweepGrid` / `PipelineSpec` sweep path and response curves. **No new framework** (Optuna, Ray Tune): with 2–4 continuous hyperparameters a coarse-then-fine grid is easier to read and harder to overfit, and `design.md` §7.4 rules out a second eval framework.
- Select on development only. Record the full response surface, not just the argmax, so flat optima are visible: if the curve is flat, prefer the simpler or production value.
- For the state-space model, hyperparameters come from the predictive likelihood (§2.3) on development. The grid is a sanity check only.

## 4. Compute

- **Fit cost:** was ≈0.2 s per fit; with the analytic gradient (#598) it is ≈7–30 ms, so DC fitting is no longer a bottleneck for score-slot sweeps.
- **Score-only mode** (#596): `fplt exp component --score-only` fits only the score slot per arm and deadline, with no Monte Carlo, and runs on vaastav-era seasons. Proposals whose measures are all `component:score` use it automatically (#601), on multi-season windows such as `2017-18..2022-23` (#600).
- **JAX: not now.** The DC fit isn't the bottleneck; the full-pipeline arms are. Reconsider if we adopt full Bayesian models (NumPyro), autodiff through a filter with many parameters, or batched `vmap` over (hyperparameter × as-of). A walk-forward refit is just a different weight mask over the same matches, so that batching is natural. If adopted: its own model kind, polars at the boundary, and an equivalence test against the scipy path.

## 5. Order of work

1. ✅ Scoreline and goal-count log-loss metrics (#589 / #594).
2. ✅ Analytic gradient (#590 / #598).
3. ✅ Score-only mode (#591 / #596); multi-season windows (#600); stage-1 screen on the proposal's declared gate metric, auto score-only, stage 2 skipped when not declared (#601); protocol in `eval-protocol.md` §1.2.
4. Re-run the half-life and two-timescale sweeps under §3: `score-protocol-dc-halflife-long` and `score-protocol-dc-twoscale-long`. The stage-1 paired SEs double as the noise floor (§3.4). Then a two-arm confirmation proposal on 2024-25 for each selected arm.
5. Promoted-team prior plus effective-weight shrink (2.4): diagnostic first, then opt-in param.
6. xG blended target (2.2): team-xG coverage diagnostic (Opta sums, Understat if present), then opt-in param, then α × ξ sweep on the recent-data window (§3.3 exception).
7. State-space kind (2.3), with xG as an optional second observation.
8. Later, depending on 1–7: lineup-aware strength (2.5), HA (2.6), market in likelihood (2.8), rating uncertainty into the MC (2.9), count distribution (2.7).

Each step is one or more small PRs (schema → producer → wiring) with tests, per `AGENTS.md` §4.

## 6. Open questions

Resolved 2026-12-01: xG option A (§2.2), long-history score-slot windows (§3.3), and the score-slot superiority + downstream non-inferiority gate (§3.3).

Still open:
1. **Understat coverage:** Understat has been down for a while. How many complete seasons of `understat_team_matches` are staged, if any? This decides whether it's a usable secondary source; v1 doesn't depend on it.
2. **Shots proxy:** stage football-data `HS`/`AS`/`HST`/`AST` (new table + schema) so xG-type levers can use the long-history window? Decide after the first 2.2 result.
3. **Penalties:** accept xG-with-penalties for v1 of 2.2 (proposed: yes)?

## References

- Brechot, M. & Flepp, R. (2020). Dealing with randomness in match outcomes: how to rethink performance evaluation in European club football using expected goals. *Journal of Sports Economics* 21(4), 335–362. <https://econpapers.repec.org/RePEc:sae:jospec:v:21:y:2020:i:4:p:335-362>
- Coekaerts, R. (2016). *Predicting football matches by quantifying the quality of goal attempts.* Master's thesis, KU Leuven. <https://www.cs.kuleuven.be/publicaties/lirias/EINDWERK/PDF/2016/MCW/0300844B.pdf>
- Dixon, M. J. & Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *JRSS C* 46(2).
- FiveThirtyEight. How our club soccer predictions work (SPI methodology). <https://fivethirtyeight.com/features/how-our-club-soccer-predictions-work>
- Koopman, S. J. & Lit, R. (2015). A dynamic bivariate Poisson model for analysing and forecasting match results in the English Premier League. *JRSS A* 178(1), 167–186. <https://econpapers.repec.org/RePEc:bla:jorssa:v:178:y:2015:i:1:p:167-186>
- Ley, C., Van de Wiele, T. & Van Eetvelde, H. (2019). Ranking soccer teams on the basis of their current strength: a comparison of maximum likelihood approaches. *Statistical Modelling* 19(1), 55–73. <https://arxiv.org/abs/1705.09575>
- Macrì-Demartino, R., Egidi, L. & Torelli, N. (2025). Bayesian weighted discrete-time dynamic models for association football prediction. arXiv:2508.05891. <https://arxiv.org/abs/2508.05891>
- Owen, A. (2011). Dynamic Bayesian forecasting models of football match outcomes with estimation of the evolution variance parameter. *IMA Journal of Management Mathematics* 22(2).
- Rue, H. & Salvesen, Ø. (2000). Prediction and retrospective analysis of soccer matches in a league. *JRSS D* 49(3).
- Wheatcroft, E. (2020a). A profitable model for predicting the over/under market in football. *International Journal of Forecasting.* <https://researchonline.lse.ac.uk/id/eprint/103712>
- Wheatcroft, E. (2020b). Forecasting football matches by predicting match statistics. *Journal of Sports Analytics.* <https://arxiv.org/abs/2001.09097>
- Wheatcroft, E. (2021). Evaluating probabilistic forecasts of football matches: the case against the ranked probability score. *JQAS* 17(4), 273–287. <https://arxiv.org/abs/1908.08980>

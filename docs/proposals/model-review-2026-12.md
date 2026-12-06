# Model and research-framework review (2026-12-04)

Status: one-off review; A and B were built or measured on 2026-12-04 (see [Status](#status-end-of-2026-12-04)). It produces two lists:
- **A.** Model weaknesses, each with the experiment that would test a fix.
- **B.** Framework changes that make hypotheses cheaper to state, run and decide.

Nothing here flips production. Each item becomes its own issue, EvalSpec or PR under [`eval-protocol.md`](../eval-protocol.md).

## Status (end of 2026-12-04)

Everything in A and B was built or measured on 2026-12-04. Production changed twice by owner approval on 2026-12-05: `dc_layered_defcon_minutes_v1` (A6), then `dc_layered_lgbm_minutes_v2` (LightGBM minutes heads, `lgbm_minutes_hist_ab` keep, plus the availability gate). On 2026-12-06 a third owner-approved flip moved it to `dc_layered_lgbm_minutes_v3` (relative play gate, provisional keep `minutes_gate_relative_ab`). No other item flipped `configs/ops/production.yaml`. Promotion stays a human call. Every holdout verdict below is **inconclusive** because one 38-GW decision series detects only about ±5 season points (HAC 95% CI half-width); the per-player metrics are where the evidence is. Generated register view: [`results.md`](../results.md).

### Model items (A)

| Item | What was done | Result (development window 2024-25 unless stated) |
|---|---|---|
| A0 | Side sources ingested; a missing required table marks the line degraded and alerts once (#660, #657, #647 `missing_inputs` tag); `match_odds` keyed on `available_at`, `fixtures.csv` captured every 3 h (#651); E0 backfill for 2024-25 / 2025-26 (#664). FDB-293 written up as a provisional keep (#653). | Data gaps closed except Understat (blocked from GHA) and API-Football (needs the `API_FOOTBALL_KEY` secret). Native MC stays a provisional keep pending a human call. |
| A1a | `dc_layered_anchored` (#630), `anchored_mean_ab`. | RMSE² 4.500 → 4.336, Spearman 0.618 → 0.655, but mean log score 1.49 → 2.95: points better, distribution broken. Holdout inconclusive. |
| A1b | `stacked_gbm_v1`, `stacked_residual_ab` (compare-engine stage 1). | RMSE production 2.659, stacked 2.626, `lgbm_direct_v2` 2.603. Stacking production outputs adds nothing over LightGBM alone. Holdout inconclusive. |
| A1c | Three-model board on 2024-25. | The gap replicates: production 2.659 vs LightGBM 2.603, worse in 37/38 GWs (per-GW MSE gap 0.488, SE 0.069). OpenFPL (degraded, no Understat) 2.747 / 2.780 on 2024-25 / 2025-26, with a +0.7–0.8 mean over-prediction that points at the adapter's availability inputs. |
| A2a | `minutes-measure`. | Needs snapshot rows; 2025-26 has none. Replaced by the A2b/A2c component metrics. |
| A2b | Isotonic minutes, `minutes_isotonic_ab`. | Brier on 60+ passed the screen, but log_60 0.338 → 0.381 and MZ slope 0.976 → 0.861. **Drop as built.** This case motivated the minutes log_60 guardrail (#667). |
| A2c | Bench-appearance minutes, `minutes_bench_ab`. | The strongest lever: Brier played 0.132 → 0.122, log_played 0.426 → 0.389, RMSE² 4.500 → 4.455, RPS 0.750 → 0.739. Keeping `hard_starters` is better than dropping it. Holdout inconclusive; **keep candidate**. |
| A3a | `match_conditioned_other_ab` on 2024-25. | log_haul 0.160 → 0.134, mean log score 1.48 → 1.37, PIT coverage 80% 0.787 → 0.812; RMSE² 4.500 → 4.510. Distribution better, points slightly worse. Holdout inconclusive. |
| A3b | Per-sim Gamma rate uncertainty (#643), `rate_uncertainty_ab`. | Every metric slightly better (log_goal 0.1218 → 0.1209, PIT 80% 0.787 → 0.798), none significant: stage 1 revert. |
| A4 | Penalty dose specs re-run after the screen fix (#640). | Bonus 0 best on every goal metric (log_goal 0.1209 → 0.1198, MZ slope 0.977 → 0.995). Holdout inconclusive. Recommendation: adopt `penalty_bonus: 0.0` as a new spec version. |
| A5 | Market vs DC on one clock (#655). | Both quoted numbers were void (pre-#602 scorer). On one clock: indistinguishable (RPS 0.2126 vs 0.2137, n = 113). |
| A6 | DEF decomposition (#654), `defcon_minutes_source: empirical` (#662), confirm-protocol defcon specs with an RMSE gate (#668, #673). | The DEF gap is defcon; the 75-minute representative halves P(award). **`defcon_bucket_minutes_ab`: keep** (`exp_20261204T194516Z_f4a779`). Empirical minutes drive the defcon λ (`dc_layered_defcon_minutes_v1` vs production). The RMSE gain is +0.0072 [0.0043, 0.0102] on GW1–19 and +0.0038 [0.0010, 0.0067] on the disjoint GW20–38 confirmation. This is the first conclusive keep of the review; **promoted to production 2026-12-05** (owner-approved flip). **`defcon_rate_ab`: revert at stage 1** (`exp_20261204T201725Z_17a1e1`): the rate model alone does not beat the mean wire on player MSE (−0.0025, q 0.66), so the provisional defcon-rate row (eval-protocol §2.4) stays provisional. A first run screened on `log_haul` despite its RMSE gate; #676 makes a gate set the default screen. |

**Follow-up runs (2026-12-05, register in [`results.md`](../results.md)):**
- `lgbm_minutes_hist_ab` (`dc_layered_lgbm_minutes_v1` vs production; selection 2022-23 + 2023-24, 75 GWs; holdout re-test 2024-25): **keep** (`exp_20261205T063810Z_af072e`). RMSE gain +0.063 [0.046, 0.081] on selection and +0.045 [0.031, 0.059] on the holdout; log_played, log_60 and brier_60 all improve, with every interval above 0. The 19-GW `lgbm_minutes_ab` stayed inconclusive only because its guardrails were underpowered. Promoted by owner approval on 2026-12-05 as `dc_layered_lgbm_minutes_v2`: v1 plus `apply_availability_gate`, because v1's heads ignored live doubtful flags. The gate is exactly 1.0 on flagless history, so v2 == v1 there and the keep carries over.
- `anchored_shape_ab` and `bench_minutes_match_other_ab`, re-run after the holdout fix (#692): inconclusive.

**Next arms suggested by these results:** bench minutes plus match-conditioned other (each fixes a different part of the distribution; built as `dc_layered_bench_match_other_v1`, EvalSpec [`bench_minutes_match_other_ab`](../../configs/evals/bench_minutes_match_other_ab.yaml)); anchoring the mean with a per-player shift that keeps the simulated shape (A1a without the density damage; built as `dc_layered_anchored_tilt_v1`, which tilts the scenario weights instead of rescaling points, EvalSpec [`anchored_shape_ab`](../../configs/evals/anchored_shape_ab.yaml)); fix the OpenFPL adapter's availability inputs before using it as a benchmark (checked in #684: no adapter bug; the bias is the model's own, see [`openfpl.md`](../openfpl.md)).

### Framework items (B)

| Item | Delivered |
|---|---|
| B1 | Inert-lever abort before stage 1 (`inert` verdict); missing-input degrade + alert; post-GW retro-predict of the challenger (#649). |
| B2 | `fplt exp run` stage 1 on the compare engine for any registered kind (#659); stage 2 decides with the EvalSpec gate, minutes log_60 guardrail (#667); confirm protocol (#668); all-insufficient stage 1 ends inconclusive (#663); one register (#671); generated results page (#674); a gate sets the default stage-1 screen (#676). |
| B3 | Non-default-only `spec_hash`; EvalSpec patch arms `{base, patch}`; `fplt spec mint` (#644). |
| B4 | Context pack (#661), proposal validation incl. inert/power/`max_proposals` (#665), auto-run on merge with `auto_run` off by default (#666), register sync (#669), challenger PR on keep (#670), weekly proposer that skips without `ANTHROPIC_API_KEY` (#672). |
| B5 | EvalSpec `gate:` with auto-verdict (#656); power estimate in preflight (#648). |
| B6 | Per-component code fingerprint cache keys, GHA cache, stage-1 fit reuse in stage 2 (#639). |
| B7 | `fplt model-health` with alert-once (#646, #649). |

**Open follow-ups:** cache keyed on per-deadline table content instead of `build_id`; register `store_doc` links for `dynamic_covariate_ratings` and `dc_layered_v4_native` name write-ups that never existed (the second should point at `archive/native-mc-promote.md`); point the archive verdict tables at `results.md`; mint winning proposal (pipeline-patch) arms; proposer de-duplication beyond the branch check.

## Evidence base

1. **Fresh backtest.** 2025-26 GW1–38 walk-forward, H=1, three models: `dc_layered_v4_native` (PRODUCTION), `lgbm_direct_v2` and `rolling_mean_v2`. The data was the local mirror, which lacks the same six tables production lacks (see A0), so the layered arm is close to production as actually run.
   ```bash
   uv run fplt compare --season 2025-26 --test-from-gw 1 --test-to-gw 38 --modes walk_forward --steps 1 --models dc_layered_v4_native lgbm_direct_v2 rolling_mean_v2
   ```
   The paired and decile numbers below come from `Store.ledger()` over the same runs, using all scored player–fixtures (n = 29,444). Pool metrics use the decision-relevant pool (n = 12,696).
2. **Recorded results.** `configs/evals/results/registry.yaml`, archived promote write-ups, and config comments.
3. **Production curate logs** (`curate.yml`, 2026-12-04).
4. **A read-through of the research loop** (`src/fplt/loop/`, experiment workflows) and the eval entry points.

Caveat: this is one season and one horizon. Treat the numbers as where to look, not as keep/drop calls.

### Headline numbers (2025-26, H=1, decision pool)

| Model | RMSE | MAE | Spearman | Top-10 precision |
|---|---|---|---|---|
| `dc_layered_v4_native` (production) | 2.738 | 1.796 | 0.537 | 0.100 |
| `lgbm_direct_v2` | **2.681** | **1.788** | **0.588** | **0.126** |
| `rolling_mean_v2` | 2.913 | 1.946 | 0.526 | 0.074 |

- **Per position:** LightGBM beats production on RMSE and Spearman in every position: DEF 2.977 vs 3.033, MID 2.527 vs 2.581, FWD 2.761 vs 2.835, GK 2.571 vs 2.616.
- **Paired, all scored rows:** squared error is worse for production in **35 of 38 GWs**. The mean per-GW MSE gap is **0.196 (SE 0.022)**.
- **Scale:** the RMSE gap is about 50 times the effect sizes recent promote-evals have been judging (around 1e-3 RMSE).
- **Blending:** the two models' errors correlate at 0.966. A 0.25 production / 0.75 LightGBM blend barely beats LightGBM alone (RMSE 1.9465 vs 1.9469, all rows).

## A. Model weaknesses and experiments

Order is by expected impact on the points the optimiser sees.

### A0. Production does not run the model that was evaluated (fix first)

- **Missing tables.** Every production curate build logs `lacks 6 table(s) required by production lines: competition_fixtures, match_odds, player_injuries, predicted_lineups, understat_player_matches, understat_team_matches`. This is a warning only (`automation/curate.py` `missing_required_tables`). In the same log, curate reports `raw source=football_data objects=1 captured_at_matches=0` and 0 objects for understat and api_football.
- **The confirmed clean-sheet prior is inert.** The one confirmed score-slot keep, `market_cs_strength: 0.5` (FDB-262/267), falls back to pure Dixon–Coles live because `match_odds` is absent. Rest and congestion features use league fixtures only.
- **Decisions that conflict with their own records:**
  - **Native MC:** production is `dc_layered_v4_native`, citing "FDB-293 native keep", but the registry records FDB-292 as **drop** (FWD signed ΔxPts CI excludes 0). There is no FDB-293 write-up in the repo.
    - *Written up 2026-12-04:* [`archive/native-mc-promote.md`](../archive/native-mc-promote.md), plus registry entry `dc_layered_v4_native_production` (provisional `keep`). The strict gate failed on FWD signed bias +7.8e-4 xPts (p = 0.027 unadjusted over five position tests; about 4% of the 0.02 \|ΔxPts\| tolerance). No L7 timing record survives. Production is unchanged, pending human re-approval or revert.
  - **Minutes P1–P6 package (FDB-257):** it is in production, but its keep run had coverage 0.000, so it was never measured.
  - **Defcon `rate` (FDB-211):** it failed confirmation on disjoint windows (FDB-255) and stays in production under the no-silent-un-flip rule.

**Fix (no experiment needed):**
- Ingest the side sources in curate.
- Make "production line input missing" fail the job, or mark the line degraded and alert.
- Re-run the CS-prior player-RMSE board as deployed.
- Write up FDB-293 or reverse it.
- Run the P1–P6 measurement on a window that has snapshot coverage.
- Framework counterpart: B1.

### A1. The layered stack loses to a direct GBM at point prediction

- **Bias.** Production under-predicts regular starters. By production xPts decile, mean predicted vs actual (all rows):

  | Decile | 6 | 7 | 8 | 9 (top) |
  |---|---|---|---|---|
  | Production xPts | 1.19 | 1.82 | 2.54 | 3.56 |
  | Actual | 1.40 | 2.14 | 2.91 | 3.57 |
  | LightGBM | 1.28 | 2.05 | 2.71 | 3.57 |

- **By position**, production vs actual mean points per fixture:
  - DEF 1.06 vs 1.23, about 14% low.
  - MID 1.11 vs 1.17.
  - FWD 1.20 vs 1.28.
  - GK 0.80 vs 0.75.
- **Earlier evidence:** LightGBM already won the 2024-25 GW1–20 bakeoff (RMSE 1.982 vs 2.006, Spearman 0.690 vs 0.670). The equal-weight combine (FDB-217) was dropped on mixed season points, not on prediction.

**Experiments:**
- **A1a. Mean-calibrated simulation** (new `dc_layered` param or kind). Keep the Dixon–Coles + minutes simulation for the distribution (needed for `p_*`, scenarios and captaincy), but rescale each player's simulated points so the mean matches a direct GBM's xPts.
  - EvalSpec: control `dc_layered_v4`, treatment is the fork.
  - Windows: development 2024-25, confirmation 2025-26 holdout.
  - Metrics: RMSE / Spearman, plus decision-board season points.
- **A1b. Stacked residual model** (new top-level kind). A GBM whose features are the layered outputs (`xpts`, `p_60`, team λ, `p_cs`) plus `lgbm_direct` features, with target actual points.
  - Same windows as A1a.
  - Bakeoff it against `lgbm_direct_v2` and production.
- **A1c. Benchmark board, run first and continuously.** Run the same three-model board on 2024-25 and on 2026-27 GW1–13, plus `archive:ep_next` on snapshot GWs. This confirms the gap is not 2025-26-specific before any build work.

### A2. Minutes under-predict appearances for mid-tier players

- **P(played) is too low.** It is under-predicted for every outfield position: DEF 0.672 vs 0.720, MID 0.626 vs 0.685, FWD 0.639 vs 0.707.
- **The gap is worst in the middle deciles:** decile 4 is 0.557 vs 0.656, decile 5 is 0.633 vs 0.754, decile 6 is 0.728 vs 0.824.
- **P(60+) is slightly too high** at the top: decile 9 is 0.838 vs 0.785.
- **Cameos are common.** 32% of appearances are under 60 minutes.
- **Reading:** the model has too few substitute cameos and slightly too many full games for nailed players. Every missed cameo is a missed appearance point. This probably explains much of A1's mid-decile bias.
- **Candidate causes:** substitute-minute histograms shrunk too hard, availability gating (`doubtful_chance` 0.5), or hard-XI demotion pushing would-be cameos to 0 instead of to the bench.
- **The opposite error live (2026-27 GW13 T-90m).** The `ep_next` divergence report (#624) shows we predict 2–3 points for defenders that FPL has at `ep_next` 0 or -1 (Dunk, Boscagli, Yoro). Palmer is 6.53 for us vs 2.00 from FPL. This suggests live availability news (`player_injuries` / `predicted_lineups`, which are missing per A0, or late status changes) is not reaching the minutes model. Check each flagged player against the PIT `player_status` at T-90m before blaming the model.

**Experiments:**
- **A2a. Localise.** Run `fplt minutes-measure` on 2025-26 split by regime (`availability` / `rotation` / `early_sub`) and position. Measurement only.
- **A2b. Isotonic recalibration of P(played) and P(≥60).** Fit on prior seasons, applied after the logits (already in the `fplt-experiments.md` catalogue).
  - Component-swap EvalSpec.
  - Metrics: Brier on played / 60, then RMSE.
- **A2c. Explicit bench-appearance model.** Model P(sub appearance | not start) from history and team context, instead of the shrunk histogram tail.
  - Ablate `hard_starters` alongside it, since it may push cameos to 0.

### A3. Haul and variance are badly under-stated

- **P(haul) is under-predicted about 2.5×:**
  - Overall, predicted 1.3% vs realised 3.5%.
  - Top decile, 5.6% vs 8.9%.
  - GK, 0.4% vs 2.9%.
- **Mean xPts is unaffected, but these feed the optimiser:** `p_haul`, `xpts_sd`, captaincy and scenario SAA.
- **Causes:**
  - Other points (bonus, saves) are independent of the simulated scoreline.
  - Players' scoring rates are fixed point estimates, with no rate uncertainty per simulation.
  - `sample_other` adds only Poisson noise around the mean.

**Experiments:**
- **A3a.** Run `match_conditioned_other_ab` (already plumbed, FDB-266). Move its window off the holdout to 2024-25.
  - Metrics: haul Brier / log, top-decile haul calibration, captain-regret proxy.
- **A3b. Rate uncertainty.** Draw each player's goal and assist weight per simulation from a Gamma posterior whose shape comes from effective minutes. New involvement param, so a new kind.
  - Same metrics as A3a, and RMSE must not get worse.

### A4. Penalties double-counted (#612)

- **Symptom:** top-decile goal probability is over-predicted (0.158 vs 0.135), while FWD and MID overall are under-predicted (0.127 vs 0.153, 0.058 vs 0.068). Goals are too concentrated on the top players.
- **Experiment:** the dose EvalSpecs `penalty_bonus_0_ab` / `penalty_bonus_01_ab` now develop on 2024-25 (#621). Re-run them.
- **Read alongside the dose results:** the top-decile goal calibration, and `use_penalty_event` (`penalty_event_involvement_ab`). The latter is not supported by native MC yet.

### A5. Score model: keep the programme, but deprioritise

- Dixon–Coles is goals-only and PL-only. ξ gives roughly one season of memory, and promoted teams start at league average.
- The odds-prior variants were contradictory across docs (RPS 0.196 vs 0.366 quoted for the same comparison) and dropped on the prematch clock.
- **Experiments:** the step-4 long-window ξ / two-timescale sweeps, the xG-blended target, and promoted-team priors, as already listed in `score-model-programme.md`.
- **Priority:** below A1–A3, because recorded score-slot effects on player RMSE are around 1e-3 while A1–A2 are around 5e-2.
- **Settle the market-vs-DC numbers first.** Do it on one clock with one scorer, so the "market beats DC" claim is either true or retired.

**Findings (2026-12-04):**

- **Neither quote is a valid comparison.** Before #602 (2026-12-01), `eval-components` and the promote-eval components suite joined realised scores onto `record_scorelines`' null `actual_home` / `actual_away` placeholders. Every 1X2 metric was therefore scored as if the match were an away win, and CS Brier against a CS that never happened (`component_eval.py` at the #529 squash, lines 288–292; fix and regression test `test_scoreline_metrics_use_realised_scores` in #602). History before #529 is squashed. That the 2026-11-23 boards ran with the bug is inferred from the signature in their recorded levels (below), not from their commits.
  - Under that bug, 1X2 RPS becomes `(p_H² + (p_H + p_D)²) / 2`, log-loss becomes `−log p_A` and CS Brier becomes `p_CS²`. On 2026-27 GW1–12 the de-vigged market scores **0.342 / 1.233** this way, against **0.212 / 1.035** under the correct scorer. The components-board numbers recorded before #602 all sit in that bugged range: DC 0.334 / 1.235, raw closing 1X2 0.366, odds-Poisson 0.363, the prematch board's 0.334–0.358, and the history-prior board's 0.32–0.34. The CS Brier values of 0.05–0.09 are `p_CS²`. Correctly scored, CS Brier is about 0.20.
  - **0.366** (raw closing 1X2, `feature-eval-pipeline.md`) is a bugged number. **0.196 / LL 0.967** (W7, `archive/promo-evals-consolidated.md`) looks like a correctly scored market. But it was set against a bugged DC (0.334 / 1.235), so "market beats DC" compared two scorers. The note "ignore void RPS 0.196" in `archive/devig-1x2-prior-promote.md` had it backwards: 0.196 is the plausible market number, and the board it was replaced by is the void one.
- **One clock, one scorer (post-#602 `run_component_eval`).** Window: 2026-27 GW1–12, the FPL-deadline clock, with `prematch_scheduled` odds admitted only when `available_at ≤ deadline_time`. That leaves 113 of the 120 played fixtures (`check_prematch_deadline_coverage`: 113 / 130 incl. unplayed GW13). Deltas are paired per fixture.

  | Arm | 1X2 RPS ↓ | 1X2 log-loss ↓ |
  |---|---:|---:|
  | `dixon_coles_v2` | 0.2137 | 1.0493 |
  | raw de-vig 1X2 (`odds_1x2`, `use_closing_proxy: false`) | 0.2126 | 1.0486 |
  | market − DC (SE) | −0.0010 (0.0081) | −0.0007 (0.0254) |

  The market and DC are **indistinguishable** at the deadline on this sample, and n = 113 has no power to separate them. "Market beats DC" is **retired** as a recorded result. It is an open question, not evidence. Closing odds score slightly better on all 120 fixtures (RPS 0.211 against DC 0.216), but that clock is post-deadline (an oracle). With the correct scorer, `dixon_coles_cs_v1` CS Brier vs `dixon_coles_v2` is home −0.0010 (SE 0.0017) and away −0.0031 (SE 0.0016) over n = 120. That is the right sign, but small.
- **Consequences.** Prematch-1x2 (FDB-216/219) was dropped, and the history prior (FDB-213) held at `tune`, on scoreline RPS / log-loss, so both calls rest on bugged metrics. Their player-RMSE readouts are unaffected (points ledger). The CS-only keep (FDB-262/267) cited CS Brier as supporting evidence, and that evidence is void. Its RMSE headline stands. The archive docs carry a dated note pointing here; the numbers were left as recorded.
- **Data gaps.** The mirror has no `match_odds`, and R2 `fplt-data/raw/football_data/` holds only `season=2026-27/captured_at=2026-12-02/E0.csv`. A powered rerun (2024-25 / 2025-26, n = 380 each) needs those seasons' E0 CSVs captured to raw. football-data.co.uk is blocked from agent sandboxes, so capture has to run in GHA `football_data.yml`. Then rerun `fplt eval-components --season <s> --from-gw 1 --to-gw 38 --score-models dixon_coles_v2 dixon_coles_cs_v1 odds_1x2_v1 --skip-sims`, plus a prematch `odds_1x2` arm. No YAML exists for that arm yet: the table above passed an inline `ModelSpec` (`odds_1x2_v1` with `use_closing_proxy: false`) through `run_component_eval(extra_score_specs=...)`. Staging the 2026-27 CSV also failed until `Coventry` / `Hull` were mapped in `configs/football_data/team_names.yaml` (#650).

### A6. Defender points under-predicted

- DEF mean is 1.06 predicted vs 1.23 actual. This season adds defensive contributions, and the defcon `rate` model failed confirmation (A0).
- **Experiment:** run `fplt other-measure` sliced to DEF to split appearance, CS, defcon and bonus residuals. Then re-run `defcon_rate_ab` on 2024-25 vs 2025-26 with the confirm protocol, including the `mean` arm.

**Findings (2026-12-04):**

- **The DEF gap is defcon.** Production (`dc_layered_v4_native`), 2025-26 walk-forward H=1, all scored DEF rows: xPts 1.062 vs actual 1.231, a gap of 0.169. The other components are calibrated (predicted / actual): `p_played` 0.396 / 0.405, `p_60` 0.310 / 0.310, `p_cs` 0.082 / 0.084, goal 0.012 / 0.013, assist 0.022 / 0.023. Realised defcon points per DEF row are 0.169, the whole gap. MID: gap 0.061, realised defcon 0.088.
- **The defcon prediction is low, worst for the best defcon defenders.** `other-measure`, GW1–10: DEF predicted other-points 0.060 vs actual 0.170. Top-quartile defcon DEFs: 0.37 predicted vs 1.25 actual defcon points per 60+ game.
- **Cold start, verified in code.** `OtherPlayer._fit_defcon_rates` skips every season whose rules award no DC (`src/fplt/models/components/other/player.py:223`, `if not rules.defensive_contributions: continue`). `configs/scoring/2024-25.yaml:31` has `defensive_contributions: []`, so only 2025-26+ rows feed the rate. The older rows carry nothing anyway: staged CBIT, tackles and recoveries are 0 for every 2021-22 to 2024-25 row in the mirror, because the vaastav adapter maps missing columns to 0 (`src/fplt/data/vaastav.py:610–615`, `_as_int` default 0). In a 2025-26 backtest the rate is therefore fitted only on GW1..k−1 of the same season. At GW1 there is no award rule at all, so the DC channel is exactly 0 (`player.py:234`, `257–259`). This does **not** apply live in 2026-27, where 2025-26 history is in the window, so the 2025-26 backtest overstates the live gap.
- **A larger cause than the cold start: the minutes representative.** `_with_rate_defcon` turns a bucket into minutes with `defcon_bucket_minutes`, defaulting to **75** for `60+` (`defcon_rate.py:21–25`; `other_player_defcon_rate_v1.yaml` keeps the default). 2025-26 DEF appearances of 60+ minutes average **87.5** minutes (MID 83.2, FWD 81.1). The `1-59` representative of 45 compares with an actual 21.9. With a threshold of 10 actions, the Poisson tail is steep in λ. An oracle check gives full-season in-sample per-90 rates to 2025-26 DEFs with ≥ 10 games of 60+ minutes (123 players):

  | Slice | Realised P(award \| 60+) | Poisson, oracle rate, 75 min | Poisson, oracle rate, actual min |
  |---|---:|---:|---:|
  | All DEF (n = 123) | 0.264 | 0.144 | 0.247 |
  | Top quartile by award rate (n = 31) | 0.540 | 0.320 | 0.503 |
  | MID, threshold 12 (n = 137) | 0.171 | 0.095 | 0.155 |

  Even with a perfect rate, 75 minutes halves P(award). Actual minutes recover most of it. The remainder fits over-dispersion (DEF action var / mean ≈ 1.4 per 60+ game vs 1 for Poisson).
- **The planned 2024-25 window cannot test defcon.** 2024-25 awards no DC, so `defcon_rate_ab` arms are identical there for the DC channel. Run defcon A/Bs on 2025-26 (disjoint GW halves) and 2026-27.

**Follow-up experiments (in order):**

1. **Bucket minutes (cheap, one lever):** an `other_player` fork with `defcon_bucket_minutes: {"0": 0, "1-59": 22, "60+": 87}` (2025-26 DEF means; or per position), evaluated against `dc_layered_v4` on 2025-26 GW1–19 / GW20–38 with the DEF and MID `other-measure` slices. Better: drive λ from the minutes component's expected minutes within the bucket rather than a constant.
2. **Measure the non-cold-start regime:** the same DEF `other-measure` and `defcon_rate_ab` (with the `mean` arm) on 2026-27 GW1–13. The mirror has 2026-27 CBIT, and the 2025-26 history is in the window.
3. **Prior for the first DC season:** a position-level (or player-level, carried by `player_key`) prior rate when the train window has no DC season, e.g. 2025-26 position rates fixed in config for 2025-26-only backtests. Or reconstruct pre-2025-26 CBIT / tackles from an external per-match source with PIT `available_at` (not in staged data today; FPL / vaastav never published them).
4. **Dispersion:** if 1–3 leave a top-quartile gap, swap Poisson for a negative binomial with a per-position dispersion.

## B. Framework changes for easier hypothesising and testing

### B1. Prove the evaluated model is the deployed model

- **Input-presence gate.** Required-table presence becomes a hard gate for production lines (A0). Run manifests record per-table input coverage.
- **Inert-lever abort.** Before any statistics, an experiment compares control vs treatment predictions on the window. If they are identical, or the lever's input coverage is 0, it stops with `inert`. Examples this would have caught: W8 `penalties_order` arms were identical, and the FDB-257 minutes package had coverage 0. Today these surface as `inconclusive` or `drop` after a full run.
- **Weekly production replay.** Re-predict the last checked GW from the live build and diff it against the official run, so drift between evaluation and production shows up within a week.

### B2. One experiment path, one register

- **Three overlapping A/B paths:**
  - promote-eval: keep / tune / drop, recorded in `results/registry.yaml`.
  - `fplt exp run`: keep / revert / inconclusive, recorded in `experiments/register.yaml`, which is empty.
  - `exp component` / proposals.
- **Two multi-arm rankers:** bakeoff and EvalSpec `arms:`.
- **Docs contradict the registry,** for example on covariates and history-prior verdicts, and on native MC.

**Change:**
- Make `fplt exp run` the only runner. Stage 1 uses promote-eval's compare as its engine; stage 2 runs decisions plus the holdout.
- Merge the two registers into one source of truth.
- Generate the docs' results tables from that register.
- Make stage 2 use the reference board, and replace `DEFAULT_DECISION` (season-points superiority) for EvalSpecs with each spec's pre-registered gate.

### B3. Make a hypothesis one file

- **Today's cost:**
  - Testing an existing param takes about 4 files per arm (fork YAML, lock line, EvalSpec, design note).
  - Adding a param to a typed component needs a **new kind**, about 10–11 files, because `spec_hash` fills in every typed default.
  - Specs allow only one level of `extends`.
- **Change:**
  - Experiment arms become patches on a base spec, which the proposal patch engine already supports. They need no ModelSpec file and no lock entry.
  - A ModelSpec plus lock entry is minted only on promotion.
  - Change `spec_hash` to hash only params that differ from their default, plus a per-kind param-schema version. Then a new param that defaults to off no longer drifts released hashes or forces a new kind.

### B4. Close the research loop

The loop is about 80% built. The manual links:
- **Context pack:** nothing writes it after post-GW.
- **Proposer:** a prompt only; no workflow runs an agent.
- **Gating knobs:** `auto_run` and `max_proposals` are defined but never read.
- **Kick-off:** dispatch is manual via UI / `gh workflow run`, plus `/run-experiment` on issues/PRs (`experiment-command.yml`, #448).
- **Register sync:** manual.

**Change:**
- post-GW writes the context pack.
- A scheduled proposer job, an agent in GHA or a cloud session, opens proposal PRs, capped by `max_proposals`.
- `experiment-validate` gates them, including the B1 inert check and B5 power.
- Merging a proposal auto-dispatches it within the GHA budget.
- The verdict syncs to the register automatically.
- A keep opens a challenger PR for human approval.
- Humans approve proposals and keeps; everything else runs unattended.

### B5. Statistical design that can say yes

- **No automatic decisions.** Auto-verdicts are always `inconclusive`, because there is no numeric `keep_if` (FDB-73). So every lever needs a hand-written call.
- **Too little power for the effects tested.** Most levers move RMSE by about 1e-3, inside the noise of one season. The real 0.057 gap above is 9 SE with plain per-GW pairing.

**Change:**
- Pre-registered numeric gates per EvalSpec.
- Preflight reports a power estimate: "this window detects ΔRMSE ≥ x at 80%", computed from the paired per-GW variance of a recent control run.
- Prefer component targets with more power (Brier on played / 60, goal-involvement log loss, haul log loss) for component levers.
- Use the long vaastav history (2016-17+) for levers that don't need snapshot fields.

### B6. Faster runs

- **Stale caches:**
  - `experiment.yml` starts cold, with no cache restore.
  - The component cache key includes the repo `code_sha`, so any commit invalidates every cached fit.
- **Wasted work:**
  - Stage 2 refits every arm instead of reusing stage-1 fits.
  - `fplt data pull` runs before validation.

**Change:**
- Key the cache on a per-component code fingerprint (module source hash plus params).
- Restore and save the cache in GHA.
- Reuse stage-1 fits in stage 2.
- Validate before pulling.

### B7. Standing model-health board

**Change:** publish a weekly and nightly board, so a regression such as "production 2% worse than LightGBM" stays visible instead of waiting for someone to look:
- Production vs best challenger (`lgbm_direct_v2`), plus `ep_next` on snapshot GWs.
- Calibration by xPts decile and position for xPts, played, 60+, goal, CS and haul.
- The paired per-GW gap with its SE.

Partly covered by `post_gw` forecast scores and the #622 / ep_next divergence work. This adds the challenger and calibration panels, plus an alert when the paired gap exceeds 3 SE for 4 weeks.

## Suggested order

1. A0 / B1 (deployed = evaluated).
2. A1c (confirm the LightGBM gap on more seasons).
3. A2a (localise the minutes bias).
4. A4 re-runs (cheap; the specs are fixed).
5. A1a, A2b and A3a as the first EvalSpecs.
6. In parallel, B3 then B4. They are what make steps 2–5 cheap to repeat.

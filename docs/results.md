# Experiment results

This page lists every experiment outcome on record. It is generated from the
one experiment register, `configs/experiments/register.yaml` (model review
B2c), which is the single source of truth. When another doc disagrees with
these tables, the register wins.

- **Written calls** are human promote calls (`written:` on a record): verdict
  keep / tune / drop / inconclusive / inert / blocked / aborted, with the
  windows and committed audits behind them. Governance resolves
  `promote-eval-run: <id>` to this verdict. A provisional call is a keep
  that a later check undermined; production follows it until an explicit
  flip PR.
- **Runner lifecycle** rows are ideas run by `fplt exp run`, with the machine
  status (proposed → queued → running → keep / revert / inconclusive / inert /
  rejected) that `fplt loop ideas sync` writes.

Do not edit between the markers. Change the register, then run
`uv run python scripts/render_results.py`. `tests/unit/test_results_doc.py`
fails when this page is stale.

<!-- BEGIN GENERATED: scripts/render_results.py (do not edit) -->

### Written calls

24 written call(s): 1 aborted, 2 blocked, 6 drop, 1 inconclusive, 13 keep, 1 tune.

| Experiment | Date | Task | Verdict | EvalSpec / path | Control → treatment | Windows | Doc |
|---|---|---|---|---|---|---|---|
| `defcon_rate` | 2026-11-23 | FDB-211 | **keep** (provisional) | [`defcon_rate_ab`](../configs/evals/defcon_rate_ab.yaml) | `dc_layered_defcon_mean_v1` → `dc_layered_v3` | primary: 2025-26 GW1–38<br>confirm: 2025-26 GW20–38<br>development: 2025-26 GW1–19<br>protocol_confirm: 2025-26 GW20–38 | [archive/defcon-rate-confirm.md](archive/defcon-rate-confirm.md) |
| `price_within_horizon` | 2026-11-23 | FDB-218 | **keep** (provisional) | decision_policy | `flat_within_horizon` → `mean_gw_delta` | primary: 2025-26 GW1–38<br>confirm: 2024-25 GW1–38 | [archive/price-within-horizon-promote.md](archive/price-within-horizon-promote.md) |
| `prematch_1x2_prior` | 2026-11-23 | FDB-216 | **drop** | [`prematch_1x2_prior_ab`](../configs/experiments/proposals/prematch_1x2_prior_ab.yaml) | `dc_layered_v2` → `dc_layered_1x2_prematch_v1` | primary: 2024-25 GW1–38<br>confirm: 2025-26 GW1–38 | [archive/prematch-1x2-prior-promote.md](archive/prematch-1x2-prior-promote.md) |
| `history_market_prior` | 2026-11-23 | FDB-213 | **tune** | [`history_market_prior_ab`](../configs/evals/history_market_prior_ab.yaml) | `dc_layered_v2` → `dc_layered_history_v1` | primary: 2024-25 GW1–20<br>confirm: 2024-25 GW21–38 | [archive/history-market-prior-promote.md](archive/history-market-prior-promote.md) |
| `forecast_combine_equal` | 2026-11-23 | FDB-217 | **drop** | [`forecast_combine_equal_ab`](../configs/evals/forecast_combine_equal_ab.yaml) | `dc_layered_v2` → `forecast_combine_equal_v1` | confirm: 2025-26 GW1–20 | [archive/forecast-combine-promote.md](archive/forecast-combine-promote.md) |
| `fpl_availability_gate` | 2026-11-23 | FDB-208 | **inconclusive** | [`fpl_availability_gate_ab`](../configs/experiments/proposals/fpl_availability_gate_ab.yaml) | `dc_layered_noavail_v1` → `dc_layered_v2` | primary: 2026-27 GW1–10 | [archive/availability-overlays-promote.md](archive/availability-overlays-promote.md) |
| `availability_injury_overlay` | 2026-11-23 | FDB-208 | **blocked** | [`minutes_injury_overlay_ab`](../configs/experiments/proposals/minutes_injury_overlay_ab.yaml) | `dc_layered_v2` → `dc_layered_injuries_v1` | — | [archive/availability-overlays-promote.md](archive/availability-overlays-promote.md) |
| `availability_predicted_xi` | 2026-11-23 | FDB-208 | **blocked** | [`predicted_xi_ab`](../configs/experiments/proposals/predicted_xi_ab.yaml) | `dc_layered_v2` → `dc_layered_predicted_xi_v1` | — | [archive/availability-overlays-promote.md](archive/availability-overlays-promote.md) |
| `devig_1x2_prior` | 2026-11-23 | FDB-207 | **drop** | modelspec | `dc_layered_v2` | — | [archive/devig-1x2-prior-promote.md](archive/devig-1x2-prior-promote.md) |
| `lineup_reopt` | 2026-11-23 | FDB-209 | **keep** | decision_policy | `lineup_reopt_false` → `lineup_reopt_true` | primary: 2025-26 GW1–38<br>confirm: 2024-25 GW1–38 | [archive/lineup-reopt-promote.md](archive/lineup-reopt-promote.md) |
| `prune_n_equivalence` | 2026-11-23 | FDB-212 | **keep** | decision_policy | `full_pool_reference` → `DEFAULT_TARGET_POOL_130` | combined: 2024-25, 2025-26 | [archive/prune-n-equivalence-promote.md](archive/prune-n-equivalence-promote.md) |
| `price_dynamics_sell_on` | 2026-11-23 | FDB-205 | **aborted** | decision_policy | — | — | [archive/price-dynamics-sell-on-promote.md](archive/price-dynamics-sell-on-promote.md) |
| `force_play_horizon` | 2026-11-23 | FDB-129 | **drop** | decision_policy | `H3_force_on` → `H8_force_off` | primary: 2025-26 GW1–38<br>confirm: 2024-25 GW1–38 | [archive/force-play-eval-promote.md](archive/force-play-eval-promote.md) |
| `cs_only_player_rmse` | 2026-11-23 | FDB-262 | **keep** | [`cs_only_player_rmse_ab`](../configs/experiments/proposals/cs_only_player_rmse_ab.yaml) | `dc_layered_v3` → `dc_layered_cs_v1` | development: 2024-25 GW1–20<br>confirm: 2024-25 GW21–38 | [archive/cs-only-player-rmse-promote.md](archive/cs-only-player-rmse-promote.md) |
| `dynamic_covariate_ratings` | 2026-11-23 | FDB-289 | **drop** | [`dynamic_covariate_ratings_ab`](../configs/experiments/proposals/dynamic_covariate_ratings_ab.yaml) | `dc_layered_v4` → `dc_layered_covariate_v1` | development: 2024-25 GW1–20<br>confirm: 2024-25 GW21–38 | [../configs/evals/results/dynamic_covariate_ratings/confirm/recommendation.md](../configs/evals/results/dynamic_covariate_ratings/confirm/recommendation.md) |
| `dc_layered_v4_native` | 2026-11-23 | FDB-292 | **drop** | [`dc_layered_v4_native_ab`](../configs/evals/dc_layered_v4_native_ab.yaml) | `dc_layered_v4` → `dc_layered_v4_native` | primary: 2025-26 GW10–17 | [archive/native-mc-promote.md](archive/native-mc-promote.md) |
| `dc_layered_v4_native_production` | 2026-12-04 | FDB-293 | **keep** (provisional) | [`dc_layered_v4_native_ab`](../configs/evals/dc_layered_v4_native_ab.yaml) | `dc_layered_v4` → `dc_layered_v4_native` | primary: 2025-26 GW10–17 | [archive/native-mc-promote.md](archive/native-mc-promote.md) |
| `defcon_bucket_minutes_ab` | 2026-12-05 | model-review-A6 | **keep** | [`defcon_bucket_minutes_ab`](../configs/evals/defcon_bucket_minutes_ab.yaml) | `dc_layered_v4_native` → `dc_layered_defcon_minutes_v1` | primary: 2025-26 GW1–19<br>confirm_retest: 2025-26 GW20–38 | [proposals/model-review-2026-12.md](proposals/model-review-2026-12.md) |
| `lgbm_minutes_hist_ab` | 2026-12-05 | lgbm-minutes-promotion | **keep** | [`lgbm_minutes_hist_ab`](../configs/experiments/proposals/lgbm_minutes_hist_ab.yaml) | `dc_layered_defcon_minutes_v1` → `dc_layered_lgbm_minutes_v1` | primary: 2022-23, 2023-24 GW1–38<br>confirm_retest: 2024-25 GW1–38 | [proposals/model-review-2026-12.md](proposals/model-review-2026-12.md) |
| `crowd_transfers_ab` | 2026-12-05 | crowd-challenger-line | **keep** | [`crowd_transfers_ab`](../configs/experiments/proposals/crowd_transfers_ab.yaml) | `dc_layered_lgbm_minutes_v2` → `dc_layered_lgbm_crowd_v1` | primary: 2022-23, 2023-24 GW1–38<br>confirm_retest: 2024-25 GW1–38 | — |
| `minutes_gate_relative_ab` | 2026-12-06 | promote-minutes-v3 | **keep** (provisional) | [`minutes_gate_relative_ab`](../configs/experiments/proposals/minutes_gate_relative_ab.yaml) | `dc_layered_lgbm_minutes_v2` → `dc_layered_lgbm_minutes_v3` | live_replay: 2026-27 GW11–13 | — |
| `chip_valued_live_ab` | 2026-12-13 | live-chip-valued | **keep** (provisional) | decision_policy | `optimised` → `valued (hold_gate chip_hold_gate_squad.yaml)` | board_replay: 2024-25, 2025-26 | — |
| `wildcard_hold_live` | 2027-01-01 | wildcard-hold-value | **keep** (provisional) | decision_policy | `valued (hold_gate chip_hold_gate_squad.yaml)` → `valued + wildcard_hold wildcard_hold_h3.yaml` | board_replay: 2024-25, 2025-26 | — |
| `mover_history_fix` | 2026-12-14 | mover-history-fix | **keep** (provisional) | modelspec | `dc_layered_lgbm_minutes_v3` → `dc_layered_lgbm_minutes_v4` | regression_tests: 2026-27 | — |

### Provisional calls

- `defcon_rate`: FDB-255 protocol reconfirm failed interim keep (RMSE worse on disjoint 2025-26 GW1–19 development and GW20–38 confirmation). Production dc_layered_v3 stays rate until an explicit flip PR — no silent un-flip.
- `price_within_horizon`: Until FDB-73 / eval protocol sets an interim keep rule and independent confirmation windows
- `dc_layered_v4_native_production`: Written keep overrides a failed strict L6 gate (FDB-292 FWD signed ΔxPts +7.8e-4, HAC CI [+8.9e-5, +1.47e-3]; unadjusted p=0.027 over five position tests). Production runs dc_layered_v4_native since FDB-293 with no surviving write-up; retained pending human re-approval — no silent un-flip (eval-protocol §2.4).
- `minutes_gate_relative_ab`: Owner-approved bug-fix flip. The A/B is inert on every allowed window (flagless vaastav seasons give a 1.0 gate in both arms; 2026-27, the only season with fpl_api flags, is the sealed holdout), so the evidence is a replay of 2026-27 GW11-13, not a runner verdict. Revisit once live post_gw forecast scores accumulate.
- `chip_valued_live_ab`: Owner-approved fix, not a runner verdict. The live planner gave an unused chip no value at the end of its 3-week horizon; the owner judged that a defect and approved `policy.chips.arm` valued on 2026-12-13. The experiment runner could not score a chip-only proposal on that date (stage 1 compares identical forecasts), so the evidence is four chip-board season replays. Four paired seasons cannot separate arms a few tens of points apart. Revisit with a decision-only experiment and with live post_gw results.
- `wildcard_hold_live`: Owner-requested fix, not a runner verdict, and the evidence is a wash. The live `valued` arm gave an unused Wildcard no value at the end of its 3-week horizon, so with no doubles or blanks it played the Wildcard on the first allowed week for any gain (GW19 2026-27 planned a GW20 Wildcard of six moves). The owner called that a poor use of the chip and asked for a Wildcard value on 2027-01-01; the switch was made for GW20. Two out-of-sample season replays are +56 and -50 points, which cannot separate the arms. Revisit with a CRN sim-season board (paired SEs) and live post_gw results.
- `mover_history_fix`: Owner-approved bug-fix flip. No A/B was run: the owner judged on 2026-12-14 that a correctness fix of this size needs no experiment. The evidence is the regression tests in #892 (context@2, with_club_at_fixture) and #899 (club_as_of_match on empirical_minutes_v2), which fail on the old rows, not a runner verdict. The effect on forecast error is unmeasured. Revisit on live post_gw forecast scores.

### Runner lifecycle (idea rows)

| Idea | Status | Spec | Experiment | Decided | Reason |
|---|---|---|---|---|---|
| `defcon_bucket_minutes_ab` | **keep** | `defcon_bucket_minutes_ab` | exp_20261204T194516Z_f4a779 | 2026-12-04 | gate on confirm re-test: rmse interval clears 0 and mean +0.0038426 >= min_effect 0; guardrails pass |
| `defcon_rate_ab` | **revert** | `defcon_rate_ab` | exp_20261204T201725Z_17a1e1 | 2026-12-04 | — |
| `anchored_shape_ab` | **inconclusive** | `configs/evals/anchored_shape_ab.yaml` | exp_20261205T043305Z_d5ca37 | 2026-12-05 | — |
| `bench_minutes_match_other_ab` | **inconclusive** | `configs/evals/bench_minutes_match_other_ab.yaml` | exp_20261205T045909Z_518e50 | 2026-12-05 | — |
| `lgbm_minutes_ab` | **inconclusive** | `configs/evals/lgbm_minutes_ab.yaml` | exp_20261205T041754Z_52c5e1 | 2026-12-05 | — |
| `lgbm_minutes_hist_ab` | **keep** | `lgbm_minutes_hist_ab` | exp_20261205T063810Z_af072e | 2026-12-05 | — |
| `2026-27-gw13-other-bps-bonus` | **proposed** | `configs/experiments/proposals/2026-27-gw13-other-bps-bonus.yaml` | — | — | — |
| `2026-27-gw13-other-match-conditioned` | **proposed** | `configs/experiments/proposals/2026-27-gw13-other-match-conditioned.yaml` | — | — | — |
| `2026-27-gw13-other-window` | **proposed** | `configs/experiments/proposals/2026-27-gw13-other-window.yaml` | — | — | — |
| `hard_starters_lgbm_ab` | **inconclusive** | `hard_starters_lgbm_ab` | exp_20261227T195631Z_a686d3 | 2026-12-27 | — |
| `penalty_bonus_lgbm_ab` | **keep** | `penalty_bonus_lgbm_ab` | exp_20261227T201726Z_fecfa4 | 2026-12-27 | — |
| `xg_blend_lgbm_ab` | **revert** | `xg_blend_lgbm_ab` | exp_20261227T204121Z_38724b | 2026-12-27 | — |
| `match_other_centred_ab` | **keep** | `match_other_centred_ab` | exp_20261227T235206Z_27d3d9 | 2026-12-28 | — |
| `match_other_lgbm_ab` | **keep** | `match_other_lgbm_ab` | exp_20261227T225300Z_0564b1 | 2026-12-27 | — |
| `crowd_transfers_ab` | **keep** | `crowd_transfers_ab` | exp_20261205T090306Z_49c344 | — | — |
| `minutes_gate_relative_ab` | **keep** | `minutes_gate_relative_ab` | — | — | — |
| `new_player_prior_ab` | **revert** | `new_player_prior_ab` | exp_20261214T132655Z_06d82a | 2026-12-14 | — |
| `new_player_prior_log_goal_ab` | **revert** | `new_player_prior_log_goal_ab` | exp_20261214T142754Z_7940b7 | 2026-12-14 | — |
| `tabicl_direct_ab` | **revert** | `tabicl_direct_ab` | exp_20261228T054533Z_429b1b | 2026-12-28 | — |

<!-- END GENERATED -->

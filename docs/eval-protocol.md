# Eval protocol — windows, keep, reference board, solver

*Standing Project protocol (2026-11-23). Complements [`feature-eval-pipeline.md`](feature-eval-pipeline.md) (runner / EvalSpec) and [`evaluation-north-star.md`](evaluation-north-star.md) (what to measure). Does not replace either.*

**Status:** Interim. Addresses the gap between promote-eval’s auto-`inconclusive` (FDB-73 thresholds unset) and recent **written** keeps (defcon-rate, price-within-horizon). Defcon-rate remains **provisional** after FDB-255 protocol reconfirm **failed** interim RMSE keep ([`archive/defcon-rate-confirm.md`](archive/defcon-rate-confirm.md)); within-horizon `mean_gw_delta` was **confirmed** under §2.3 (FDB-256 — [`archive/price-forecast-confirm.md`](archive/price-forecast-confirm.md)).

**Related tasks:** FDB-225 (this doc + reference board + north-star fixes), FDB-228 (deterministic HiGHS), FDB-227 (decisions-suite gate — §8, landed in loader), FDB-226 (v3 rename plan — stub §9).

| Item | Owner | Status |
|---|---|---|
| 1 Windows + interim keep | FDB-225 | This doc §1–§2 |
| 2 Reference board config | FDB-225 | This doc §4 + `configs/boards/reference.yaml` |
| 3 Production model rename (`dc_layered_v3`) | FDB-226 | Sibling (§9) |
| 4 Decisions suite gate | FDB-227 | Landed — §8 + loader |
| 5 Deterministic HiGHS | FDB-228 (+ FDB-225) | This doc §5 |
| 6 North-star doc fixes | FDB-225 | This doc §6 |

---

## 1. Season windows

Every promote registers **three** roles for each season it touches. Windows must be declared in the EvalSpec / promote plan **before** looking at confirmation numbers.

| Role | Purpose | Hard rules |
|---|---|---|
| **Development** | Tune doses, pick among candidates, debug coverage | May overlap other levers’ development windows. **Not** a keep window. SPA/MCS here is descriptive only and burns the shared budget (§3). |
| **Confirmation** | Written keep / drop / tune | **Non-overlapping** with that lever’s development window (disjoint GW ranges and/or a different season). Do not re-select the dose on this window. |
| **Sealed** | Held out for a later claim (Tier B/C, multi-season, or a second confirmation) | No peeking for the current lever. Unfinished / not-`data_checked` GWs are sealed by default. |

### 1.1 Default per-season map (until a lever overrides in its plan)

| Season | Development | Confirmation | Sealed |
|---|---|---|---|
| `2024-25` | GW1–20 | GW21–38 | — (fully historical; treat GW21–38 as confirmation only once) |
| `2025-26` | GW1–19 | GW20–38 (finished GWs only) | Unfinished GWs until `data_checked` |
| `2026-27+` | First half of finished GWs | Second half of finished GWs | Next unfinished stretch + next season |

Live-only fields (defcon awards, snapshot `penalties_order`) set `window.seasons` explicitly and still split development vs confirmation **inside** that season without GW overlap.

**Anti-pattern (do not repeat):** primary GW1–38 + “confirmation” GW20–38 on the same season. That confirmation is nested, not independent.

**Holdout guard.** `2025-26` is also the standing holdout (`standing_holdout_season`). `fplt exp run` (the `experiment` workflow) rejects an EvalSpec whose window includes the standing holdout season, because its stage 2 would stop inconclusive; promote-eval (preflight and `--dry-run`) only warns, since it never plays the holdout and the `2025-26` row above stays valid there. Every path rejects a stage-1 window shorter than `loop.stage1_min_gws` (8) GWs and GWs outside 1..38 (design §7.4). For an EvalSpec meant for `fplt exp run`, develop on `2024-25` until the holdout rolls forward, or use the confirm protocol below. Check a spec without data with `fplt exp run <spec> --validate-only`; the `experiment` workflow runs it before `fplt data pull`.

**Confirm protocol (`protocol: confirm`, B2).** Some levers can only be tested on the standing-holdout season, such as the live-only defcon awards (2025-26 onward). Their EvalSpec can opt in to the development / confirmation split of the table above instead of the holdout:

```yaml
window: {seasons: ["2025-26"], from_gw: 1, to_gw: 19, ...}   # development
protocol: confirm
confirm_window: {season: "2025-26", from_gw: 20, to_gw: 38}  # confirmation
```

How `fplt exp run` treats it:

- **Selection.** Stage 1 screens on `window`, and stage 2 selects on it.
- **Re-test.** The selected arm alone is re-tested on `confirm_window`, not on the standing holdout. The window is frozen in the manifest with role `confirm_retest`, and the touch is logged under its season.
- **Overlap.** The season-level holdout guard is waived only in this mode. The two windows must instead share no `(season, GW)`: the EvalSpec rejects an overlap at load, and stage 2 re-checks it.
- **Sealed GWs.** Both windows must lie in complete seasons, at or before the standing holdout. A later season (2026-27, the sealed row above) is a structural failure, so `fplt exp run` never plays it.

promote-eval ignores `confirm_window` and runs `window`, as before; the confirmation run there stays `--from-gw/--to-gw`. Both fields are left out of the dump when unset, so other specs keep their `eval_spec_hash`. `defcon_rate_ab`, `defcon_bucket_minutes_ab` and `lgbm_minutes_ab` use this protocol.

**Stage-1 screen metric (`fplt exp run`).** The default follows the slot the treatment changes (diff of control vs treatment component specs): score → `components/rps`; minutes → `components/brier_60`, guarded by `components/log_60`; involvement → `prediction/log_goal`; other → `prediction/log_haul`; a top-level change or several slots → `prediction/mse_mean` (player RMSE). An EvalSpec can name it as `screen_metric: <stage>/<metric>` (e.g. `prediction/log_goal` on the penalty specs). **A `gate:` sets the default.** Without `screen_metric`, a pre-registered gate puts its own stage-1 loss first (`exp_run.gate_screen_metric`: `rmse` → `prediction/mse_mean`, `brier_60` → `prediction/brier_ge60`, other event losses by name; `spearman` and `top10_precision` keep the slot default). The slot candidates follow, so the slot guardrails still apply. Before this, `defcon_rate_ab` gated on RMSE but screened on the `other` default `prediction/log_haul` and reverted at stage 1 without its RMSE question being asked. **Any registered kind (B2a):** when an arm is not a layered `CompositePredictor` (`stacked_gbm`, `forecast_combine`, `lgbm_direct`, baselines ...), stage 1 runs promote-eval's compare engine instead: a walk-forward `compare_models` run per arm on the stage-1 window under the promote-eval CRN seed, scored on the decision pool with the paired per-GW losses of `intervals.per_gw_losses` (`prediction/mse_mean` by default; a declared `screen_metric` must be a `prediction/*` loss such as `prediction/mae` or `prediction/log_haul`). Each arm runs at its own `n_sims` (no reduced stage-1 count). `fplt exp run <spec> --validate-only` prints `slot=compare` for these specs. A screen metric that is identical for control and every treatment arm, or a component metric of a slot the treatment does not change, ends the run `inconclusive` at stage 1, never `revert`; so does a stage 1 where every treatment arm has fewer than `loop.stage1_min_gws` paired GWs (design §7.4). **Screen guardrails (B2b):** the default minutes screen also requires that `components/log_60` does not clearly worsen. The test is non-inferiority on the paired per-GW series, with the margin `loop.stage1_guardrail_max_worsening` (0.001). A survivor whose interval lies entirely below `−0.001` stops at stage 1 with `stop_reason` `stage1_guardrail`. An unresolved guardrail still passes to stage 2. This rule was added because `minutes_isotonic_ab` passed `components/brier_60` (+0.0032) while log_60 got clearly worse (0.338 → 0.381). A declared `screen_metric` carries no guardrail.

### 1.2 Score-slot levers (decided 2026-12-01)

A lever that changes only the score component (Dixon–Coles decay, two-timescale, priors, state-space…) needs only fixture results, which go back far beyond the FPL-snapshot era. One season (~380 matches) is too few to separate close team-strength models, so score-slot levers use a long development window instead of the §1.1 map. Rationale and evidence: [`proposals/score-model-programme.md`](proposals/score-model-programme.md) §3.

| Role | Seasons | Use |
|---|---|---|
| **Development** | `2017-18..2022-23` once older results are staged (#606, design §13.1). Flag 2019-20 restart and 2020-21 no-crowd seasons in slices. Re-screen on the full window before any confirmation run (existing long proposals may still declare the interim `2021-22..2022-23` until re-cut). | Stage-1 screen of every arm, dose selection, response curves |
| **Confirmation** | `2023-24` and `2024-25`, minus any season the same lever was already screened on | Two-arm run (control vs the selected arm only); written keep / drop on the score slot; no re-selection |
| **Holdout** | Standing holdout (`2025-26`) | Selected arm only (`fplt-experiments.md` §8) |

**Gate.**
1. *Stage 1 (development):* superiority on the score slot, screened on **`scoreline_logloss`** (exact-scoreline ignorance score), declared as the proposal's `component:score` gate entry. `rps`, `logloss`, CS Brier and goal-count log-loss are reported alongside, not screened.
2. *Confirmation:* same direction on `scoreline_logloss` on the confirmation window.
3. *Downstream:* the confirmed arm then runs the full layered pipeline on the confirmation seasons as a **non-inferiority** check on player RMSE (decision-relevant pool) and season points. A score-slot tweak cannot move season points detectably, so season points are never the superiority gate for these levers.

**Score-only.** Proposals whose measures are all `component:score` run stage 1 score-only (only the score slot is fitted; no Monte Carlo) and skip stage 2.

**Stage-2 horizon.** Stage 2 plays the decision simulation at the manifest `horizon`: `max(suites.steps, 1)` for an EvalSpec, `stage2_horizon` for a proposal (default 1). Run time grows with it: each deadline forecasts `horizon` target weeks and the planner solves a `horizon`-week MILP. A model whose forecasts do not reach a planned week fails with `HorizonNotHonouredError` (no silent shorter plan). `summary.md` records the horizon used.

**Recent-data exception.** A score lever that needs data only available recently (e.g. Opta team xG from 2022-23) uses development `2023-24`, confirmation `2024-25` and the standing holdout, with a disjoint GW split inside a season if more confirmation capacity is needed (§1). Expect lower power.

**Re-runs of levers already screened on a season** (the 2026-27 GW13 half-life and two-timescale sweeps used `2023-24`): that season leaves their confirmation set, so their confirmation is `2024-25` only.

---

## 2. Interim keep rule (written calls)

### 2.1 Runner vs written call

| Layer | Behaviour |
|---|---|
| **`fplt promote-eval` auto-verdict** | Improvement levers stay **`inconclusive`** (or **`drop`** on coverage / leak / mean-PPG), or stop **`inert`** before any statistics when the arms cannot differ (§2.5). An EvalSpec with a pre-registered **`gate:`** block is decided **`keep` / `drop` / `inconclusive`** by that gate (§2.7). Equivalence keeps §3.2 identity / interval rules. |
| **Written call** in the promote doc / Project store | May be **`keep` / `tune` / `drop`** under this interim rule. The runner does not apply `keep_if`. |

This closes the “inconclusive-only forever” vs “we already flipped production” contradiction without inventing numeric ε in the runner.

A gate auto-`keep` is a development-window result. Production flips still need §2.2 step 2, confirmation on a non-overlapping window. Re-running the same gated spec on the confirmation window is the intended way to get it.

### 2.2 Written `keep` (improvement levers)

This section is the improvement track. A bug fix promotes on the correctness track instead (§2.8).

All of the following:

1. **Primary (development or a declared primary board):** treatment better on the **headline** metric — RMSE on the decision-relevant pool for mean-seeking forecast levers; season points for decision-policy levers; `scoreline_logloss` for score-slot levers (§1.2, which also sets their windows and downstream non-inferiority check). W9-style MAE-worse / RMSE-better → prefer RMSE ([`archive/w9-mae-rmse-reading.md`](archive/w9-mae-rmse-reading.md)).
2. **Confirmation:** same directional call on a **non-overlapping** confirmation window (§1). Dose / arm selection must not use confirmation rows.
3. **SPA / MCS (§3):** if several arms shared the confirmation window, treatment is inside the model confidence set (or SPA does not reject it vs control). SPA on the development window alone is **not** a keep.
4. **Slot / components:** when the lever targets a component slot, the slot metric is not worse on confirmation (else **`tune`**).
5. **Preflight:** coverage and leak gates pass (or an explicit `allow_low_coverage` story that forces `inconclusive` / no keep). Once F4 lands, the declared-source coverage check (§2.9) must also pass. It has no override.

Written **`drop`:** confirmation worse on the headline, or an entirely-bad HAC/bootstrap interval on confirmation, or a failed plan gate listed in the promote plan.

Written **`tune`:** mixed metrics, nested/overlapping windows only, or development win without confirmation.

### 2.3 Decision-policy keeps

Same shape via chip / horizon boards ([`archive/promote-pipeline-unified.md`](archive/promote-pipeline-unified.md) / FDB-129): primary season board → confirmation season → optional N6 SE when claiming chips / H. Control and treatment differ by **one** policy flag. Report against the **reference board** (§4).

### 2.4 Provisional / confirmed keeps (as of 2026-11-23)

| Keep | Status | Notes |
|---|---|---|
| Defcon-rate → production `dc_layered_v3` (now on `dc_layered_v4`) | **Provisional** (FDB-255 confirm **fail**) | Protocol disjoint GW1–19 / GW20–38 failed interim RMSE keep ([`archive/defcon-rate-confirm.md`](archive/defcon-rate-confirm.md)). Leave production rate until an explicit flip PR. Re-tested 2026-12-04 under the confirm protocol (`exp_20261204T201725Z_17a1e1`): stage-1 revert on `prediction/mse_mean` (rate −0.0025 vs the mean wire, q 0.66). Still unconfirmed. Compose renamed in FDB-226 (frozen mean-wire `dc_layered_v2`); CS bump FDB-267. |
| Club of a past match → production `dc_layered_lgbm_minutes_v4` (over `dc_layered_lgbm_minutes_v3`); challenger `dc_layered_lgbm_crowd_v3` | **Provisional keep → production** (owner-approved bug-fix flip 2026-12-14) | No A/B was run: the owner judged the fix needs no experiment. v3 joined a player's latest club onto every past appearance, so a mid-season mover's pre-move matches carried the new club's home / away side, opponent strength, rest days and double-gameweek flag. v4 reads the club as of each match: `context@2` in the LightGBM heads (#892) and `club_as_of_match` on the `empirical_minutes_v2` base (#899). Evidence is the regression tests in those PRs; the effect on forecast error is unmeasured. Register `mover_history_fix`; flip PR cites `experiment-run: mover_history_fix`. Revert to `dc_layered_lgbm_minutes_v3` only by an explicit flip PR. Revisit on live post_gw forecast scores. |
| Relative play gate → `dc_layered_lgbm_minutes_v3` (parent of production `dc_layered_lgbm_minutes_v4`; over `dc_layered_lgbm_minutes_v2`); challenger `dc_layered_lgbm_crowd_v2` | **Provisional keep → production** (owner-approved bug-fix flip 2026-12-06) | `minutes_gate_relative_ab` is inert on every allowed window (flagless history gives a 1.0 gate in both arms; 2026-27 is the sealed holdout). Evidence is a replay of 2026-27 GW11–13: GW13 Brier played 0.103 → 0.086, Brier 60+ 0.127 → 0.114, Σp_played 279 → 302 (307 played), xPts RMSE 1.933 → 1.884. Revisit on live post_gw forecast scores. |
| LightGBM minutes → `dc_layered_lgbm_minutes_v2` (production 2026-12-05 → 2026-12-06) (over `dc_layered_defcon_minutes_v1`) | **Keep → production** (owner-approved flip 2026-12-05) | `lgbm_minutes_hist_ab`, confirm protocol (`exp_20261205T063810Z_af072e`), tested on `dc_layered_lgbm_minutes_v1`: pre-registered RMSE gate passes on 2022-23 + 2023-24 (75 GWs, +0.0634, HAC CI [0.0462, 0.0806]) and on the 2024-25 holdout (+0.0446, [0.0307, 0.0586]); log_played / log_60 / brier_60 guardrails pass. v2 adds `apply_availability_gate` (heads × the base's FPL availability gate), which is exactly 1.0 on flagless history, so v2 == v1 there. Register `lgbm_minutes_hist_ab`; flip PR cites `promote-eval-run: lgbm_minutes_hist_ab`. Revert to `dc_layered_defcon_minutes_v1` only by an explicit flip PR. |
| Empirical defcon minutes → `dc_layered_defcon_minutes_v1` (over `dc_layered_v4_native`; ancestor of production `dc_layered_lgbm_minutes_v4`) | **Keep → production** (model review A6; owner-approved flip 2026-12-05) | `defcon_bucket_minutes_ab`, confirm protocol on 2025-26 (`exp_20261204T194516Z_f4a779`): pre-registered RMSE gate passes on GW1–19 (+0.0072, HAC CI [0.0043, 0.0102]) and on the disjoint GW20–38 (+0.0038, [0.0010, 0.0067]). Register `defcon_bucket_minutes_ab`; flip PR cites `promote-eval-run: defcon_bucket_minutes_ab`. Revert to `dc_layered_v4_native` only by an explicit flip PR. |
| Within-horizon `mean_gw_delta` price forecast (live default) | **Confirmed** (FDB-256) | Independent confirmation season 2024-25 logged under §2.3 — [`archive/price-forecast-confirm.md`](archive/price-forecast-confirm.md). Live default stays. |
| CS-only `market_cs_strength=0.5` → production `dc_layered_v4` | **Keep** (FDB-262 / FDB-267) | Player/RMSE + CS Brier on 2024-25 GW1–20 / GW21–38 ([`archive/cs-only-player-rmse-promote.md`](archive/cs-only-player-rmse-promote.md)). Opt-out `dc_layered_nocs_v1`; frozen pre-CS `dc_layered_v3`. |
| Native MC → production `dc_layered_v4_native` (ancestor of production `dc_layered_lgbm_minutes_v4`) | **Provisional** (FDB-293 over FDB-292 L6 **fail**) | Strict L6 failed on one gate: FWD signed ΔxPts +7.8e-4, CI excludes 0. Mean \|ΔxPts\| 0.008 and haul Brier pass ([`archive/native-mc-promote.md`](archive/native-mc-promote.md), reconstructed 2026-12-04). Retained pending human re-approval; revert to `dc_layered_v4` only by an explicit flip PR. |

**CS Brier in the CS-only row.** The CS Brier deltas quoted in [`archive/cs-only-player-rmse-promote.md`](archive/cs-only-player-rmse-promote.md) predate the #602 components-scorer fix, which scored every match as an away win (CS Brier became `p_CS²`). Treat them as void. The keep stands on its pre-registered player RMSE gate (confirm HAC CI [0.00056, 0.00387]), which the bug did not touch. Re-score CS Brier with the fixed scorer before citing it again.

Do **not** silently un-flip provisional rows. New levers must follow §1–§2; revisit provisional rows when sealed / confirmation capacity exists.

### 2.5 Inert levers (abort before statistics)

An A/B whose arms cannot differ is not evidence. It burns a full run and then reads as `inconclusive` or `drop`, which invites a wrong "the idea failed" call. W8 `penalties_order` (arms identical) and the FDB-257 minutes package (input coverage 0) both went that way ([`proposals/model-review-2026-12.md`](proposals/model-review-2026-12.md) B1). Promote-eval and `fplt exp run` now stop such a run with verdict **`inert`** before any statistics:

0. **Identical specs (before anything runs).** The treatment or a dose arm resolves to the control's ModelSpec: same `spec_hash` after `extends` / overrides / defaults, which also covers the same `model_id`. `fplt exp run` raises `InertSpecDiffError` before submitting and promote-eval preflight fails (`fplt.backtest.inert_spec`). Equivalence kinds (`environment` / `refactor`) compare one spec across code versions by design and are not checked.
1. **Coverage 0.** The EvalSpec's declared `gates.coverage` metric reaches no target row (numerator 0). Coverage above 0 but below `min_coverage` stays the `drop` gate. `allow_low_coverage: true` skips this rule (the formula may undercount); the identity checks still run.
2. **Pre-check.** Control and every treatment arm predict `inert_precheck_gws` GWs (default 3, spread evenly over the window, first and last included) under the shared promote-eval CRN seed. Identical predictions (`xpts` / `xpts_sd` within `inert_xpts_abs`, `p_*` within `inert_prob_abs`) stop the run in minutes.
3. **Full window (promote-eval).** After compare, the arms' own runs are compared on the whole window before deltas / intervals are computed.

Tolerances and the pre-check size live in `configs/loop.yaml`; an EvalSpec overrides them under `gates.inert` (`enabled`, `xpts_abs`, `prob_abs`, `precheck_gws`; `precheck_gws: 0` turns only the pre-check off). `inert` is distinct from `drop` (the lever ran and lost) and `inconclusive` (the lever ran and the effect is unclear): it means fix the lever's input, flag wiring or window, then re-run. It is recorded in `recommendation.md`, `summary.json` / `audit.json` (`inert` block), the experiment `verdict.json` (`overall: inert`, `stopped_at: inert`), the idea register (`running → inert`) and, when written up, the promote-results registry (`verdict: inert`). Promote-eval exits 1 on `inert`.

### 2.6 Power estimate (before a run)

Most levers move player RMSE by about 1e-3, inside one season's noise, so a run on a window that cannot detect the plausible effect is wasted ([`proposals/model-review-2026-12.md`](proposals/model-review-2026-12.md) B5). `promote-eval --dry-run` prints, and preflight records in `summary.json` / `audit.json` (`power` block), the smallest effect the window detects:

`power: this window detects ΔRMSE >= x at 80% power (alpha 0.05; …)`, with x = (z₁₋α/₂ + z_power) · sd(d_t) / √n.

- **Paired** (preferred): `d_t` are the per-GW RMSE differences of earlier backtest runs of the control and the treatment on this window.
- **Control only** (no earlier treatment run): an upper bound, using √2 · sd of the control's per-GW RMSE. Paired arms share each GW's noise, so the real figure is usually far smaller.
- **None**: no earlier backtest run of the control on the window. Preflight fits nothing to produce one: per-GW losses only come from a backtest run's ledger, and producing that is a full walk-forward backtest of the control. With a `gate:` block, `fplt exp run` refuses a checked metric that has no estimate (`NoPowerEstimateError`, E2). The error names the `fplt backtest --season … --from-gw … --to-gw … --models <control>` run per window season that gives the window an estimate. In CI the `experiment.yml` job first pulls those runs read-only from `fplt-lab` (`fplt exp pull-control-runs <spec>`), so a backtest must have been pushed there (run with `FPLT_LAB_BUCKET` set).

`n` is the planned window's GW count. `alpha` / power come from `configs/loop.yaml` (`power_alpha`, `power_target`). The estimate uses the iid standard error; per-GW losses are mildly autocorrelated, so treat it as slightly optimistic. If x is far above any plausible effect, lengthen the window or pick a higher-power target (component Brier / log loss) before running. With a `gate:` block (§2.7) the estimate is in the gate's metric at the gate's `alpha`, and a positive `min_effect` below x is refused: `fplt exp run` raises `UnderpoweredExperimentError` before submitting anything (`fplt.backtest.power_gate`; `--dry-run` still prints the warning). See §2.7 for the `allow_underpowered` override. Experiment proposals get the same checks at proposal time: `fplt exp validate` fails an undetectable `expected_effect` / margin and, when it can read a runs catalog, a window with no estimate, unless `gates.allow_underpowered` (E5; [`agents/experiment-proposer.md`](agents/experiment-proposer.md)). `fplt exp run` on a proposal refuses both, any missing estimate included.

---

### 2.7 Pre-registered numeric gate (`gate:`)

An EvalSpec may declare its decision rule before it runs (FDB-73). Specs without `gate:` behave as before (auto `inconclusive`).

```yaml
gate:
  metric: log_goal          # rmse (default), mae, spearman, top10_precision,
                            # brier_/log_ + played | 60 | goal | assist | cs | haul
  min_effect: 0.0005        # metric units, positive = treatment better
  alpha: 0.05               # two-sided, both HAC and bootstrap CIs
  min_gws: 30               # optional; default loop.stage1_min_gws
  guardrails:
    - {metric: rmse, max_worsening: 0.002}
```

The gate uses the paired per-target-GW series `d_t = control − treatment`, on the same decision pool and HAC + stationary-bootstrap intervals as the descriptive table. Higher-is-better metrics are negated first, so positive always favours the treatment.

- **`keep`**: both intervals lie above 0, the mean is ≥ `min_effect`, and every guardrail passes non-inferiority (its interval lies above `−max_worsening`).
- **`drop`**: both intervals lie below `min_effect`, so the effect is confidently smaller than the one worth having. A guardrail that clearly fails (its interval lies below `−max_worsening`) is also `drop`. Promote-eval exits 1.
- **`inconclusive`**: anything else. That includes fewer than `min_gws` paired GWs, an unresolved guardrail, a dirty tree with `--allow-dirty`, or `allow_low_coverage`.

**Guardrail margins need power too.** A guardrail passes only when its interval clears `−max_worsening`. If the treatment does not change the metric at all, that happens with probability `Φ(max_worsening / se − z)`. So a margin smaller than the window's detectable effect for that metric mostly ends `inconclusive`, even when the treatment improves the metric slightly. `fplt exp run` refuses such a gate before submitting (`UnderpoweredExperimentError`, `fplt.backtest.power_gate`), using a power estimate per guardrail metric from earlier runs (`power.guardrail_margin_warning`); `--dry-run` prints the same text. A checked metric with no earlier runs on the window has no estimate, and that is refused too (`NoPowerEstimateError`; backtest the control on the window first, §2.6). **Override:** `gate.allow_underpowered: <reason>` runs anyway, logs the unresolvable or unestimated thresholds, and caps the verdict at `inconclusive` (a holdout `keep` becomes `inconclusive`; `revert` stays). An unset override is omitted from the dump, so existing `eval_spec_hash` values do not change. Two runs on 2026-12-05 showed this:
- `lgbm_minutes_ab` on 19 GWs: log_60 HAC SE ≈ 0.010, so it detects about 0.027.
- `anchored_shape_ab` on 38 GWs: log_haul SE ≈ 0.0027 detects about 0.0076, and log_goal SE ≈ 0.002 detects about 0.0056.

Both won RMSE clearly but were held at 0.001 / 0.002 margins. Either size margins to the window, or lengthen the window.

Component levers should gate on the target they move, such as `log_goal` for an involvement lever or `brier_60` for minutes. A target metric has far more power than player RMSE (model review B5). Pydantic validates the block: the metric must have a per-GW series, the direction must match it, and guardrails must be unique and must not repeat the primary metric. A gate also needs `suites.prediction` and is not allowed on equivalence kinds. Structural preflight rejects a window with fewer GWs than the gate needs. The decision is written to `summary.json` (`deltas.gate`) and to `recommendation.md`.

**`fplt exp run` stage 2 (B2b).** `submit_batch` freezes the block into the experiment manifest (`gates["gate"]`), and stage 2 decides with it instead of the default holdout season-points superiority. Every stage-1 survivor is scored with one-step walk-forward predictions on the selection window: one shared CRN seed per season, the decision pool, and the same paired series as promote-eval. Then:

- the best `keep` arm (highest mean) is re-tested with the same gate on the holdout, and `keep` / `drop` / `inconclusive` there becomes `keep` / `revert` / `inconclusive`;
- when every survivor is `drop`, the run reverts at stage 2;
- otherwise, or when no holdout series exists, the run is `inconclusive`.

Without `protocol: confirm`, the re-test runs on the standing holdout season (GW1–38). With it, the re-test runs on `confirm_window`. Each gate readout is written to `verdict.json` `gates[]` (`stage: gate:selection | gate:holdout`, `arm`, `status`, plus the `GateDecision` numbers).

### 2.8 Promotion tracks (G1)

*Accepted 2026-12-06 (fail-loud proposal §G1). Margins decided 2026-12-07. Implementation is sequencing #34. Design §7.4.*

A spec declares `track: correctness` or `track: improvement` (the default).

| Track | For | Gate | Power (E1) |
|---|---|---|---|
| **Correctness** | A bug fix. The spec names it as `fixes: <issue or PR>`, and that PR carries the regression test showing the bug. | **Non-inferiority** on the gate metric and every guardrail: the paired HAC + bootstrap interval lies above `−non_inferiority_margin[metric]`. | The window must resolve the margin at `power_target`, or preflight raises `UnderpoweredExperimentError`. |
| **Improvement** | Anything else | Superiority as in §2.2 / §2.7 | Binding: `min_effect` must be detectable. If no window can detect a plausible effect, the superiority test is not run: the change either runs on the non-inferiority gate and is kept by a written call that argues prior plausibility, or it is dropped. |

A buggy model is wrong whatever its RMSE says, so a fix does not have to win. It only must not get clearly worse. This replaces owner-approved one-off bug-fix flips such as `minutes_gate_relative_ab` (§2.4). `allow_underpowered` caps either track at `inconclusive`. Confirmation (§1), the declared-source coverage check (§2.9) and the inert check (§2.5) apply to both tracks.

**Margins (owner decision 2026-12-07).** One margin per metric in `configs/loop.yaml` under `non_inferiority_margin`, starting from the guardrail margins EvalSpecs already use:

| Metric | Margin |
|---|---|
| `brier_60`, `log_60`, `log_played`, `log_goal` | 0.001 |
| `log_haul` | 0.002 |
| player RMSE | 0.005 (about 0.25% of RMSE ≈ 2.0) |

Revisit the values after the first two correctness-track runs. G3 then files the provisional rows of §2.4 under the track each belongs to, with their existing evidence.

```yaml
track: correctness
fixes: "#612"               # or the issue / PR URL with the regression test
gate:
  metric: log_goal          # needs a non_inferiority_margin; no min_effect
  guardrails:
    - {metric: rmse, max_worsening: 0.005}   # loop.yaml margin is used instead
```

`keep` needs every interval (HAC and bootstrap, gate metric and each guardrail) to lie strictly above its `−margin`. `drop` follows when any of them lies entirely below its `−margin`. Anything else is `inconclusive`. The stage-1 superiority screen does not stop a correctness arm. An arm still stops at stage 1 for a clear stage-1 guardrail failure or too few GWs. Margins are frozen into the experiment manifest at submit.

### 2.9 Declared-source coverage (F4)

*Accepted 2026-12-06 (fail-loud proposal §F4, decision 4). Implementation is sequencing #30. Design §5.2.*

Every arm's `ModelSpec.data_sources` declares coverage floors (`train_coverage` per training season, `predict_coverage` per predicted GW). `fplt exp run` / `submit_batch` check every arm × deadline of every window (selection, confirm / holdout) after the data pull and before anything is submitted or fitted. A source below its floor raises `MissingDataError(table, column, season, gw, coverage, required)`.

There is **no partial-coverage escape**. No flag, no per-season exemption, and `allow_low_coverage` does not relax it (that flag concerns the lever's coverage metric, §2.5). If a window season lacks a declared source (for example vaastav seasons without availability snapshots, or older seasons without odds), reformulate the experiment: narrow `train_window`, choose another window, or drop the source from the spec.

*As implemented (step 30).* The check runs in `submit_batch` and, for proposals, in `submit_proposal`, before any experiment is written (`fplt.backtest.coverage_preflight`). The windows are the selection seasons and the re-test window stage 2 would play: the `confirm_window` under `protocol: confirm`, else the standing holdout. Every arm's ModelSpec (control, treatment, dose arms, baselines) is checked at fit and at predict (horizon `suites.steps`) at each staged deadline. On selection windows, fit uses the longer of the arm's `seasons_back` and `window.seasons_back`, because the inert pre-check and the compare engine train with `window.seasons_back`. One `CoveragePreflightError` names the first failing arm / window / deadline / phase / table / column / season / GW / coverage / floor and counts the other failures. promote-eval preflight lists the same error as a failure. `--validate-only` skips the check. A resumed experiment is not re-checked, but each of its fits still runs the check.

## 3. SPA / MCS budget

Hansen SPA and the model confidence set are **shared** across every EvalSpec / bakeoff that touches the same `(season, GW window, metric family)`.

Rules:

1. **Pre-register** multi-arm looks that share a window (bakeoff YAML, `dose_arms:` / `baselines:`, or a list in the promote plan). Only `dose_arms` are candidates: `fplt exp run` stage 2 may select one. `baselines` are comparison-only and are never selected, kept or minted.
2. Each shared window has a **budget of one** championship-style SPA/MCS readout for keep purposes. Extra descriptive tables are allowed but must say “does not burn / does not keep.”
3. Development-window SPA never promotes. Confirmation-window SPA may support a written keep (§2.2.3).
4. Re-running SPA after peeking at rankings on the same window is forbidden; move to a fresh window or the sealed role.

---

## 4. Reference board

Versioned flags live in [`configs/boards/reference.yaml`](../configs/boards/reference.yaml). Load via `fplt.optimise.reference_board.load_reference_board`.

Boards that claim live-comparable season points **report against this config**. Live `run_plan` / automation defaults **must match** (enforced by unit tests). Ablations flip one flag at a time and name the flip in the scoreboard / promote doc.

| Flag | Reference / live |
|---|---|
| `horizon` | `3` (`DEFAULT_PLAN_HORIZON`) |
| `chip_arm` | `valued` (`DEFAULT_LIVE_CHIP_ARM`; `optimised` before 2026-12-13, so earlier reference-board season points are not comparable) |
| `hold_gate` | `chip_hold_gate_squad.yaml` (`DEFAULT_LIVE_CHIP_HOLD_GATE`, under `configs/optimise/`) |
| `force_play` | `true` |
| `lineup_reopt` | `true` |
| `price_forecast` | `mean_gw_delta` (`DEFAULT_LIVE_PRICE_FORECAST_METHOD`) |
| `bench_weight` | `0` (`configs/squad_state.yaml`) |
| `model` | `dc_layered_lgbm_minutes_v4` (`configs/ops/production.yaml`) |
| HiGHS (boards) | §5 — deterministic; live planner may keep the 600s / gap `1e-3` production knobs |

Chip-board **control** A/Bs may omit `--price-forecast` on purpose; say so. The reference row for “what live would score” includes `mean_gw_delta`.

**Tip:** record git SHA (and prediction `model_id` when relevant) beside every board archive.

---

## 5. Deterministic HiGHS (boards)

Chip-board path (`run_chip_decision_board` → `simulate_decisions` → `plan_squad`) uses `HighsSolveOptions.board_deterministic()`:

- `time_limit=None` (no wall-clock cut-off; prove / finish)
- `threads=1`, `parallel="off"` (single-thread pin; `apply` calls `Highs.resetThreadScheduler` first so prior prune / default-thread solves cannot leave `kNotset`)
- fixed `random_seed=0`
- `mip_rel_gap=0.0`, `accept_time_limit=False`

**Sanity check:** run the same chip-board twice on identical staged data + tip → **identical season totals** (and identical per-GW points). If totals diverge, the board is not publishable — fix seed / thread / time-limit leakage before claiming a keep.

Live `fplt plan` keeps `HighsSolveOptions.open_fpl_defaults()` (600s, gap `1e-3`) so unattended solves stay bounded.

---

## 6. North-star alignment

- RMSE headline for mean-seeking boards; MAE secondary ([`evaluation-north-star.md`](evaluation-north-star.md), [`archive/w9-mae-rmse-reading.md`](archive/w9-mae-rmse-reading.md)).
- `lgbm_direct_v1` trains with LightGBM `objective: regression` (L2); `metric: mae` is monitoring only — do not describe it as an MAE-objective median model.
- Decision-sim bars are **points-at-rank** under reference-board rules (anchor **2400** ≈ OR ~573k in 2024-25; **2235** in 2025-26). See [`evaluation-north-star.md`](evaluation-north-star.md) §2.

---

## 7. Checklist (operator card)

0. **Plumbing is not done.** Every feature that lands measurement or forecast plumbing (new EvalSpec, ModelSpec fork, staged table consumer, coverage gate, etc.) **must kick off this promote pipeline** — development → confirmation → written keep/drop/tune. Do **not** stop at the plumbing PR. The board that the EvalSpec defines is the next required step; a merged EvalSpec without a written call is incomplete work.
1. Name one lever; fork YAML / policy flag; production unchanged until flip PR.
2. Declare development / confirmation / sealed windows (§1).
3. Run primary / development suite; record SPA budget use (§3). An `inert` stop (§2.5) is a broken lever, not a result: fix its input and re-run.
4. Run confirmation on a non-overlapping window (**fresh `FPLT_DATA_DIR` / empty ledger** — reusing the development data root contaminates prediction summary and HAC via the shared ledger cache).
5. Written call under §2; mark **provisional** if confirmation is weak or nested. Record it as `written:` on `configs/experiments/register.yaml` and regenerate [`results.md`](results.md) with `scripts/render_results.py` (B2c).
6. Flip PR only after keep; update defaults + prefs + design; never chat-only. Registry keep ≠ production flip.
7. Decision boards: reference config (§4) + deterministic HiGHS (§5); tip + run-twice check.
8. ModelSpec season/squad-points claims: `claim: squad_points` + `suites.decisions: true` (§8).

---

## 8. Decisions suite gate (FDB-227)

**Rule:** any EvalSpec that claims **season points** or **squad points** must set:

```yaml
claim: squad_points
suites:
  decisions: true
```

and run at tier **S3+** (S0–S2 force decisions off and fail this claim).

| Claim | When to use | Decisions suite |
|---|---|---|
| `forecasts` (default) | RMSE / Brier / slot metrics / equivalence | Off (default) |
| `squad_points` | “This ModelSpec earns more season / squad points” | **Required on** |

Enforced in `fplt.backtest.promote_eval.EvalSpec` / `decisions_claim_failures` (load + preflight):

- `claim: squad_points` + decisions off → fail.
- Forecast claim whose `question` / `description` / `change.notes` / `report.title` names `season points`, `squad points`, `mean ppg`, or `realised points` while decisions is off → fail (reword or flip the claim).
- Equivalence kinds cannot take `claim: squad_points`.

**Not this gate:** decision-**policy** levers (`force_play`, `DEFAULT_PLAN_HORIZON`, chip arm, lineup reopt, sell-on). Those are chip-board / `fplt sim-season` A/Bs, not ModelSpec EvalSpecs — see [`archive/promote-pipeline-unified.md`](archive/promote-pipeline-unified.md). Promote-eval’s decisions suite remains the chips-off-shaped bridge for ModelSpec season-points claims (P4). The `fplt exp run` stage-2 decision series reads an arm's `policy.chips.arm` / `force_play` / `hold_gate` when they differ across arms (chips off otherwise), and refuses an arm that differs from control in any other pipeline field it does not read (`UnhonouredPipelineFieldError`; [`design.md`](design.md) §5.2, decision series rows). A proposal whose arms differ from control only in `policy.chips` skips stage 1 and is judged by stage 2 alone under the existing stage-2 rule (`fplt exp run <proposal>`; the skip is recorded in `screen.parquet`, `verdict.json` and `summary.md`; [`design.md`](design.md) §5.2, proposal experiments).

**Wiring:** scaffold `configs/evals/example_model_squad_points.yaml`. Existing real EvalSpecs on main are forecast claims (`decisions: false`); none asserted season points, so none were flipped.

Canonical detail: [`feature-eval-pipeline.md`](feature-eval-pipeline.md) §4.2 and §8.

---

## 9. ModelSpec versioning (FDB-226 done)

Production `dc_layered_v2` was edited in place when defcon-rate flipped (`4d715b5`). **FDB-226** froze mean-wire `dc_layered_v2` (pre-flip `model_id`) and moved production to `dc_layered_v3`. **FDB-267** moved production to `dc_layered_v4` (`market_cs_strength=0.5`) without editing `dc_layered_v3` in place. Do not edit a released production ModelSpec in place again — bump the versioned YAML and retarget ops / forks. Boards label `name (model_id)` so a stable name alone cannot hide a hash change.

**Patched arms (B3c).** To test one param change, write the treatment (or a `dose_arms` / `baselines` entry) as `{base: dc_layered_v4, patch: {components.involvement.params.penalty_bonus: 0.0}}` in the EvalSpec instead of forking a ModelSpec and adding a lock line. `fplt exp run` materialises the arm in memory under a deterministic `<base>__p<hash>` name. Only a keep mints a file: `fplt spec mint <eval> --name <new>` writes the ModelSpec YAML and lock entry. Run it in the promotion PR, which is still human-approved.

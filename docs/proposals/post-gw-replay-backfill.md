# Post-GW history for GW1–12 2026-27 (replay backfill)

Status: accepted 2026-12-06 (owner: A replay the production primary, `dc_layered_lgbm_minutes_v3`; B forecasts only; C GW1–12, degraded for GW1–10; D dedupe first). In progress, task #40: PR 0 dedupe (#729) and PR 1 identity (#730) merged; PR 2 producer (`replay_forecasts`, #731); PR 3 scoring (`run_post_gw_replay`, live wins over replay in the dedupe, #732); PR 4 CLI `fplt post-gw-replay` + `post-gw-replay.yml`. Replay **scoring** runs are `kind=official` so they land in `fplt-data`; ops ticks find earlier post_gw runs in their GHA cache, so the PR 4 workflow shares the `ops` concurrency group and the ops-state cache.

## Problem

The experiment loop's brief, forecast-score aggregates and post-GW drivers rank
gaps from **season-to-date** post_gw runs. Live post_gw runs exist only from
GW13 2026-27: official T−90m pointers start at GW13 (`fplt-data/official/season=2026-27/`
holds `gw=13`, `gw=14` only). So every season-to-date number rests on one or
two gameweeks:

- `forecast_score_agg` block-bootstrap CIs over 1–2 GWs are useless;
- the oracle attribution driver needs `MIN_ATTRIBUTION_GWS`=2 scored GWs and uses up to 8;
- the signal screen's residual panel is one GW deep.

Live history fills this at one GW a week (8 GWs by about GW21). The question is whether
replaying GW1–12 is worth it now.

The manager's own team already has GW1–13 history: the `actual` line (#717)
reads public entry picks from GW1. This proposal is about **forecast** history.

## Prerequisite bug (fix first, regardless of this proposal)

`_prior_forecast_scores` (`src/fplt/automation/post_gw.py`) globs every local
`runs/run=*/forecast_scores.parquet` and filters by season / model / `gw <
key.gw`, with **no dedupe by run**. Each `POST_GW_ANALYSIS_VERSION` bump
re-scores checked GWs as new write-once runs (version 4 is live), so a GW
scored by N runs is counted N times in later season-to-date aggregates. The
same pattern needs checking in the line-forecast and driver readers. Fix: keep
the newest succeeded post_gw run per `(season, gw, model_id)`, with a
regression test. A backfill would make the double count worse.

## Proposal

### What is replayed: forecasts, not decisions (recommended)

For each GW in the window, the **current production spec** fits and predicts
from a PIT view at that GW's deadline, with the `points_pmf` / `points_pmf_gw`
tables the official slate writes. post_gw then scores those forecasts:
`forecast_scores`, `forecast_score_agg`, `biggest_misses`, and calibration.

Decisions are **not** replayed by default:

- the primary line's squad history is the manager's real squad (`actual`
  line), not a plan the pipeline never made;
- a full virtual season (`simulate_decisions` from GW1) is path-dependent and
  answers a different question (decision policy), which the backtester's
  decision suite already covers.

Optional extension (decision B below): a one-step replay line that plans from
the **real** squad each GW (state from the previous GW's entry picks and
entry history). It is comparable with `actual` week by week.

### PIT and input caveats (must be visible in every output)

| GWs | `player_status` source | Effect |
|---|---|---|
| 1–10 | vaastav backfill only (one row per GW, `available_at` = deadline − 30 min, no news / chance flags) | Availability gate and injury overlay are inert; minutes forecasts are *less* informed than live ones would have been. Rows stamped after T−90m must not be visible to a T−90m view. |
| 11–12 | `fpl_api` snapshots (from 2026-11-19) | Close to live. |

Other inputs: `predicted_lineups` exist only from 2026-12-05, so no replay GW has
them; `match_odds` prematch captures are sparse early in the season. Each replay
run records `missing_inputs` (existing B1 tag) and a `degraded_inputs` note in
its summary.

The replay uses today's staged data at each GW's PIT cutoff. Late corrections
FPL made after a deadline are invisible to the PIT view, as in the backtester.

### Labelling: replay never passes for live

- Replay predict runs: `RunManifest.mode="backtest"` (an existing value) with
  `kind="adhoc"`. The run fingerprint covers `kind` but not `mode`, so the
  replay fingerprint must add `mode` (or a `replay` extra) so a replay can
  never satisfy a live `by_fp` lookup. That is a small fingerprint change, and
  no `RunKind` value is added.
- Replay post_gw runs: manifest tag `source=replay`, the same mechanism as
  `missing_inputs`, because `RunManifest` is `extra="forbid"` and an older
  `prod` tag must still parse it.
- Readers: season-to-date forecast aggregates and the brief **include** replay
  rows but report `n_live_gws` / `n_replay_gws`, and the brief's evidence names
  both. `line_comparison` and the scorecard **exclude** replay runs, since no
  decision was made. When a GW has both live and replay runs, live wins (by the
  dedupe above).
- `summary.md`, the context pack and the Last-week UI show "GW1–12 replayed
  with <model_id>, inputs degraded for GW1–10".

### Where it runs

The runs must land in `fplt-data` (`runs/`, catalog), which agents may not
write. So it is an owner-dispatched GitHub Actions workflow
(`post-gw-replay.yml`, `workflow_dispatch`, inputs `season`, `gws`, `spec`),
calling one CLI command (`fplt post-gw replay --season 2026-27 --gws 1-12
--spec <name>`). The workflow stays thin and the logic lives in library modules
(AGENTS.md §2 Orchestration). It is idempotent: a GW whose replay fingerprint
is already in `by_fp` is skipped.

Cost: fit (about 30 s) + predict (15–35 s) + PMF + post_gw scoring per GW, about
1.5–2 min. GW1–12 comes to roughly 20–25 min in one job, on free Actions minutes.

### PR split (each under about 200 lines of non-test code)

0. **Bug:** dedupe prior post_gw rows by newest run per `(season, gw, model_id)`, with a regression test.
1. **Identity:** the replay fingerprint (adds `mode=backtest`) and the `source=replay` tag, plus a design.md §4.3 update.
2. **Producer:** `fplt.automation.post_gw_replay.replay_forecasts(season, gws, spec)`, writing replay predict runs with PMF from PIT views (reusing the official slate's predict + PMF path). Tests use a synthetic season.
3. **Scoring:** `run_post_gw_replay`, the forecast-only post_gw tables tagged `source=replay`; readers count and label live and replay GWs; summary text.
4. **Wiring:** CLI command + `post-gw-replay.yml` + docs. The owner dispatches it once.
5. *(Optional, decision B)* the one-step real-squad replay line.

## Decisions for the owner

A. **Which spec to replay.** Recommended: whatever is primary when it runs. If
`dc_layered_lgbm_minutes_v3` is promoted first, replay v3, so the history is
for the model actually live. Season-to-date forecast scores filter by
`model_id`, so a history under a model no longer live is ignored after a flip.

B. **Forecasts only, or also the one-step decision line?** Recommended:
forecasts only first; add the line if the forecast history proves useful.

C. **Window.** Options:
- GW1–12, flagged degraded for GW1–10 (most history, weakest inputs);
- GW11–12 only (live-quality inputs, but only +2 GWs);
- skip the replay and wait for live history (8 GWs by about GW21).

Recommended: GW1–12 with the degraded flag. Minutes calibration for GW1–10 is
then a known underestimate of live quality, so the brief should down-weight it.
The scoreline / involvement components are not affected by the missing flags.

D. **Do the prerequisite dedupe fix now?** Recommended yes, independent of A–C.

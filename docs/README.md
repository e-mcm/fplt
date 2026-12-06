# Docs index

Authoritative architecture is **[`design.md`](design.md)**. Everything else here is a focused companion — do not fork a second design doc.

## Core companions

| Doc | Audience | Use when |
|---|---|---|
| [`design.md`](design.md) | Humans + agents | Contracts, PIT, schemas, models, optimiser, GHA+CLI orchestration §8, storage layout |
| [`ops-runbook.md`](ops-runbook.md) | Ops / agents | Live alert → one-command fix (ops-01..ops-11), local secrets, heartbeats, season rollover, hand-run GW |
| [`blank-week-prod-plan.md`](blank-week-prod-plan.md) | Ops / agents | Empty-squad / blank-week `fplt plan` with production model + live defaults |
| [`next-gw-actions.md`](next-gw-actions.md) | Ops / agents | Logged-in squad: browser auth → production `fplt predict` → next-deadline `fplt plan` (not `apply --confirm`) |
| [`feature-eval-pipeline.md`](feature-eval-pipeline.md) | Modelling / agents | Promote-eval, bakeoffs, control vs treatment, keep/drop |
| [`evaluation-north-star.md`](evaluation-north-star.md) | Eval / agents | Forecast / decision / live aims; RMSE headline; points-at-rank bars (2400 / 2235) |
| [`results.md`](results.md) | Humans + agents | Every experiment outcome on record (written calls, provisional keeps, runner verdicts), generated from the one experiment register (B2c) |
| [`eval-protocol.md`](eval-protocol.md) | Eval / agents | Windows, interim written keep, reference board, HiGHS; `claim: squad_points` decisions gate |
| [`benchmark-archives.md`](benchmark-archives.md) | Eval / agents | `benchmark_projections` table (ep_next / OpenFPL / FPL Review) |
| [`openfpl.md`](openfpl.md) | Ops / agents | OpenFPL subprocess setup and season floor |
| [`model-landscape.md`](model-landscape.md) | Humans + agents | How the layered model, LightGBM, OpenFPL, tabular foundation models and deep learning differ and connect |
| [`fpl_review.md`](fpl_review.md) | Ops | Manual FPL Review CSV ingest (no scrape) |

## Measurement CLI companions

Diagnostic boards (measurement only — no keep A/B, no production flip).

| Doc | Use when |
|---|---|
| [`minutes-measurement.md`](minutes-measurement.md) | Snapshot minutes measurement split + misses (FDB-246) |
| [`predicted-xi-audit.md`](predicted-xi-audit.md) | Predicted XI accuracy audit + late re-predict hooks (FDB-253) |
| [`other-points-measurement.md`](other-points-measurement.md) | Other-points / haul measurement + match residual (FDB-240) |

## Proposals (`proposals/`)

Specs-only plans not yet design-canonical — implement via follow-on issues/PRs.

| Doc | Use when |
|---|---|
| [`proposals/fplt-data-model.md`](proposals/fplt-data-model.md) | Proposed data model / table contracts |
| [`proposals/fplt-experiments.md`](proposals/fplt-experiments.md) | Experiments platform / harness design |
| [`proposals/fplt-ui-design.md`](proposals/fplt-ui-design.md) | UI / dashboard design proposal |
| [`proposals/model-improvement-toolkit.md`](proposals/model-improvement-toolkit.md) | Model improvement toolkit: error attribution, signal screen, fast component experiments, two-stage screening, optimiser levers |
| [`proposals/experiment-loop.md`](proposals/experiment-loop.md) | Weekly experiment loop: post-GW brief → agent proposals → kick-off → GHA runner → UI results → (optional) challenger |
| [`proposals/score-model-programme.md`](proposals/score-model-programme.md) | Score model (Dixon–Coles) programme: candidate changes (two-timescale, xG, state-space, priors), fair-comparison protocol, compute |
| [`proposals/weekly-lines-and-post-gw.md`](proposals/weekly-lines-and-post-gw.md) | Weekly model tiers (primary / shadow lines / prediction-only), post-GW analysis, forecast evaluation statistics |
| [`proposals/post-gw-replay-backfill.md`](proposals/post-gw-replay-backfill.md) | Replay GW1–12 2026-27 forecasts so post-GW season-to-date stats have history; prerequisite dedupe bug; owner decisions |
| [`proposals/model-review-2026-12.md`](proposals/model-review-2026-12.md) | One-off model + research-framework review (2026-12-04): weaknesses with experiments to test fixes; framework changes for cheaper hypotheses |
| [`proposals/fail-loud-correctness.md`](proposals/fail-loud-correctness.md) | Fail-loud correctness programme: guards per bug kind (grain, meaning, calculation, workflow, promotion stats), declared model data sources, impossible experiments refused at preflight, T−90m fails on missing data |

## Archive (`archive/`)

Completed decision records, promote plans, and finished proposals. Kept for history — not live procedures. Prefer [`design.md`](design.md), [`feature-eval-pipeline.md`](feature-eval-pipeline.md), and [`eval-protocol.md`](eval-protocol.md) for current process.

| Path | Contents |
|---|---|
| [`archive/`](archive/) | Written promote / confirm calls, consolidated promo rollups, one-off decision notes |
| [`archive/promote-plans/`](archive/promote-plans/) | Plans that drove those boards |
| [`archive/proposals/`](archive/proposals/) | Completed proposals (`r2-data-bucket-plan`, `data-rollout-plan`, `ops-hardening-issues`, `weekly-ui-milestone`) |

Board parquet/logs stay in the Project store (`internal/…`), not this repository — see [`archive/promote-archives.md`](archive/promote-archives.md).

## Standing rules (agents)

- Start from [`AGENTS.md`](../AGENTS.md) + the design sections named by the issue.
- Prefer updating these files over inventing parallel docs under `src/` or Project store.
- Repo layout cheat-sheet: root [`README.md`](../README.md). Per-directory maps: `configs/`, `scripts/`, `src/fplt/`, `tests/`, `external/`, `mc/` ([`mc/README.md`](../mc/README.md) — `fplt-mc` native kernel; agents must not compile).

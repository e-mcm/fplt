# Fail-loud correctness programme

Status: proposed 2026-12-06; owner decisions recorded 2026-12-06 (§Decisions). **T−90m fails when a declared input is missing. No fallback line, no degraded run** (§F6). All decisions are recorded; the last ones on 2026-12-07. The design PR (§Sequencing #20) writes the accepted contracts into `docs/design.md` §4.4, §4.6, §5.2, §7.4 and `docs/eval-protocol.md` §2.8–§2.9 before any implementation (AGENTS.md §1, §7).

## Problem

Bugs keep reaching `main`, experiments and production, even with roughly 350 unit-test files and a 95% diff-coverage gate. They fall into five kinds, and most sit at the joins between well-tested units, where an assumption is stated nowhere or only in prose:

| Kind | Examples | Why unit tests missed it |
|---|---|---|
| **Grain / row count** | #379 UI joined PIT-versioned `players` without taking the latest row (xPts multiplied); #609 summed snapshot copies (~577×); #565 price forecast needed per-snapshot dedupe; #115 duplicate prediction xpts; #62 double-counted ledger actuals; #552 accidental cross join (OOM); #729 post_gw prior scores counted once per run | Builders produce one row per key, so the test never sees the duplicate |
| **Meaning** | xG including penalties combined with a separate penalty term (double count); `apply_availability_gate` is exactly 1.0 on flagless history, so a "gated" model is ungated in backtests | The same wrong belief is in the code and in its test |
| **Calculation** | #602 components scorer scored every match as an away win (CS Brier became `p_CS²`); #587 stage-1 `p` was NaN for every arm; #572 PMF event probabilities outside [0, 1]; #714 RPS skill | Tests checked shape or compared code against itself, not hand-worked values |
| **Workflow** | #708 T−90m retry failures; #689 release gate refused every release; #435 curate timed out for days; #338 capture green on a maintenance page; #278 R2 secrets never reached jobs; #369 / #380 / #381 catch-up and fingerprint bugs | One integration test (`tests/integration/test_ops_pipeline_e2e.py`); the CLI chain is never run end to end on awkward calendars |
| **Promotion statistics** | `minutes_gate_relative_ab` inert on every allowed window, so production moved by an owner-approved bug-fix flip; native MC and defcon-rate stuck "provisional" | Most levers move player RMSE ~1e-3, below one season's detectable effect; the power check only warns |

There is a sixth cross-cutting problem: **silent degradation**. Code that notices something is wrong carries on:

- `PITView.table()` returns every snapshot; `latest()` is opt-in.
- None of the `.join(` calls in `src/fplt` (153 files) passes polars `validate=`.
- None of the 13 staged schemas (`schemas/staged.py`) declares a unique key; ~24 schema files have models without one.
- Models and features have ~135 empty-frame branches and ~56 `fill_null` calls. Some are modelling choices; others silently change the model. Example, `models/components/involvement/rates.py`: if `player_status` or its penalty-order column is missing, it returns `{}` and the involvement model behaves as if nobody has a penalty order.
- `ModelSpec` has no list of data sources. `_KIND_INPUT_TABLES` (`store/fingerprint.py`) lists tables per kind for cache keys and pulls, but nothing enforces it at read time, and an undeclared kind "could read anything".
- `configs/ops/input_coverage.yaml` defaults to `on_missing: degraded`: production publishes and predicts with a missing input and only records `missing_inputs`.
- `promote-eval` power checks (`backtest/power.py` `min_effect_warning`, `guardrail_margin_warning`) return warning text; the run proceeds. No control backtest means "no estimate", not a refusal.

## Principles

1. **Assumptions are executable.** An assumption about data, meaning or workflow lives where it is checked: a schema key, a join `validate=`, a field description enforced by a meta-test, a contract test. Prose docs are generated from those where possible.
2. **Fail loudly, early, and with a name.** Missing data, an impossible experiment, or a duplicate key raises a named exception that says which table / season / GW / metric. No silent fallback.
3. **Fallbacks and overrides live in config, never in code.** If a source is absent for some seasons, the spec says so. If an experiment is knowingly underpowered, the EvalSpec says so. Either is recorded and can never produce a `keep`.
4. **A bug fix ships a guard for its whole kind.** AGENTS.md "bug → regression test" becomes "bug → regression test + kind guard": answer *what check would have caught every bug like this one?*

## Workstreams

### A. Grain and joins

- **A1 Join guard.** A guard test like `tests/unit/test_gameweek_window_guard.py`: every `.join(` in `src/fplt` passes `validate=` (`"1:1"`, `"m:1"`, `"1:m"`, or `"m:m"` with a comment), unless it is on an allowlist with a reason. Fix existing joins one package per PR (`data/`, `features/`, `models/`, `backtest/`, `automation/`, `analysis/`, `ui/`). No contract change.
- **A2 Declared grain on every schema.** Meta-test: every `pa.DataFrameModel` declares `Config.unique`, or a `grain_exempt = "<reason>"` class attribute. Staged snapshot tables declare their key including `available_at` (e.g. `PlayerStatusSchema`: `season, player_key, available_at`). Separately each staged schema declares its **entity key** (the key without `available_at`), which A3 and F4 use. Schema change: needs sign-off.
- **A3 Latest-by-default PIT reads (accepted).** `PITView.table(name)` returns the latest row per entity key at the cutoff for snapshot tables; `PITView.history(name)` returns every visible version. Removes the #379 / #609 trap. PIT semantics change: lands via the design PR with a §4.4 update in `docs/design.md`. Migration: every existing `table()` caller is reviewed; callers that need history switch to `history()` in the same PR, with a test.

### B. Meaning of columns

- **B1 Mandatory field descriptions.** Meta-test: every field in staged and feature schemas has `pa.Field(description=...)` stating unit, what is included (penalties, own goals, bonus), source and sign convention. Start with the xG family.
- **B2 xG meaning by description, not rename (decided).** Column names stay. B1 descriptions on every xG-family field (`xg`, `xa`, `expected_goals`, `xg_chain`, ...) state whether penalties are included, and the B4 identity test pins the penalty term to being counted once. No `STAGING_VERSION` or feature version bumps.
- **B3 Generated data dictionary.** `make data-dictionary` writes `docs/data-dictionary.md` from schema descriptions and keys; `make check` fails if it is stale.
- **B4 Accounting identities on recorded data.** Property / fixture tests on the recorded fixtures in `tests/fixtures/`, not only synthetic builders: penalty expectation counted exactly once across involvement and penalty components; Σ player expected goals ≈ team expected goals per fixture; component breakdown sums to total xPts; PMFs sum to 1; a double GW gives two player–fixture rows and a blank GW none.

### C. Calculations

- **C1 Golden tests.** Every scorer and metric (Brier, RPS, log score, CS Brier, scoreline log-loss, HAC / bootstrap interval helpers, gate decisions) gets at least one test against a value worked out by hand in the test's docstring, including a home win, an away win and a draw.
- **C2 Metamorphic tests.** Swapping home and away mirrors the score model's outputs; adding a zero-minutes player leaves others unchanged; duplicated input rows raise; row order does not change outputs.
- **C3 Differential tests.** Extend `tests/fixtures/mc_golden` checks: native vs Python MC, and analytic vs MC on small cases, within tolerance.
- **C4 Runtime sanity on predictions.** Extend `configs/output_sanity.yaml` and `fplt.optimise.sanity` from realised points to predictions and features (xPts per fixture, minutes probabilities, PMF mass, rows per player–GW). Checked when the slate writes predictions; a breach fails the run.

### D. End-to-end workflow tests

- **D1 Tiny-world builder.** Extend `tests/builders_e2e.py`: one synthetic season of ~5 GWs with a double GW, a blank GW, a postponed fixture, a player who changes club, a GW with `data_checked` false, and variants with one staged table missing or one column all null.
- **D2 CLI chain tests** (`tests/integration/`, `@pytest.mark.slow`): curate → predict → plan → post_gw; `exp run --validate-only` and preflight; ops-tick T−90m happy path **and** the missing-input failure path from F6 (asserts non-zero exit, no plan, no pointer, alert emitted).
- **D3** Every workflow bug from now on adds a tiny-world scenario reproducing it.

### E. Experiments that cannot pass fail before running

- **E1 Power gate is an error.** `promote-eval` preflight, `--dry-run` and `exp run` / `submit_batch` raise `UnderpoweredExperimentError` when the window's detectable effect exceeds the gate's `min_effect` (or a plausible-effect ceiling in `configs/loop.yaml` when no `min_effect`), or any guardrail's `max_worsening` is below its detectable effect.
- **E2 No estimate means compute or refuse.** If no earlier control backtest exists, preflight runs a cheap control-only estimate on the window; if it cannot, it refuses.
- **E3 Static inert check before compute.** Refuse when the resolved control and treatment specs are identical, or every input the treatment changes is null or constant over the window (uses `data_sources` from F1 once landed; until then the spec diff only). Would have stopped `minutes_gate_relative_ab` before it ran.
- **E4 Explicit override with a verdict cap.** `allow_underpowered: "<reason>"` in the EvalSpec skips E1 / E2, is recorded in `summary.json`, `audit.json` and `verdict.json`, and **caps the verdict at `inconclusive`**. Mirrors `allow_low_coverage`.
- **E5 Proposer loop.** The experiment proposer validates proposals with the same preflight and rejects impossible ones at proposal time (`docs/agents/experiment-proposer.md`).

### F. Declared data sources; missing data fails

- **F1 `ModelSpec.data_sources`.** Each spec YAML lists the staged tables and columns it reads, with a coverage rule per source for the training window and the predicted GW. A source not listed is not read. Composite specs: union of components. Shape (to settle in the design note):
  ```yaml
  data_sources:
    player_fixture_stats: {columns: [minutes, goals_scored, ...], train_coverage: 0.95, predict_coverage: 1.0}
    player_status: {columns: [chance_of_playing_next_round, penalties_order], train_coverage: 0.95, predict_coverage: 1.0}
  ```
  `ModelSpec` shape change: lands via the design PR. `data_sources` is part of `model_id`; existing ids move once, through an alias map (§Decisions 2).
- **F2 Every kind declares what it can read.** Move `_KIND_INPUT_TABLES` next to each kind as a class attribute; `@register_model` fails without it. Spec validation: `data_sources` ⊆ kind capability; required sources of the kind ⊆ `data_sources`. Remove the "undeclared kind reads every table" branch in `component_input_tables`.
- **F3 Scoped `PITView`.** Models receive a view exposing only declared tables and columns; any other read raises `UndeclaredTableError`. Feature `inputs` enforced the same way. Contract test (`tests/contracts/`, parametrised over registered specs): fit and predict on a recording view; read set must equal the declared set, which catches undeclared reads and declared-but-unused sources.
- **F4 Coverage contract.** At fit and predict, each declared source is checked against its coverage rule; failure raises `MissingDataError(table, column, season, gw, coverage, required)`. **No partial-coverage escape (decided):** if a training or evaluation season lacks a declared source (vaastav has no availability snapshots, older seasons have no odds), the run raises and the person must reformulate: narrow `train_window`, pick a different window, or drop the source from the spec. `promote-eval` / `exp run` preflight runs the same check over the whole window, so the error comes before any compute.
- **F5 Remove silent fallbacks.** Audit the ~135 empty-frame branches and ~56 `fill_null` calls in `models/` and `features/`. Each is either a documented modelling choice (comment stating why: blank GW, prior for a player without history) or becomes a raise, with a regression test. Lint guard: no `column not in frame.columns` checks in model or feature code (the schema guarantees columns). A few components per PR.
- **F6 T−90m fails on missing data, no fallback (owner decision 2026-12-06).**
  - The official slate checks the build against the decision lines' declared `data_sources` **before** predicting (gated on F1; not patched onto `required_tables` first, §Decisions 7), and raises if any is missing or below its coverage floor. No plan, PMF or pointer is written; the job exits non-zero.
  - No fallback `ModelSpec` and no degraded run. The `missing_inputs`-recorded-but-ran path for official runs is removed.
  - `configs/ops/input_coverage.yaml` `on_missing: fail` for production decision lines.
  - ntfy alert and a runbook entry (`docs/ops-runbook.md`, `automation/runbook.py`) saying which table is missing and how to re-run once it is fixed.
  - **Shift left:** curate already checks input coverage every 15 minutes. A readiness checkpoint (e.g. T−24h and T−6h) runs the same check and alerts, so a missing source is found with hours to fix it, not at T−90m.
  - Shadow lines keep per-line isolation (#389), so one failing shadow line cannot block the decision slate, but each fails on missing data instead of predicting degraded.
  - **Before flipping:** read the live `status/curated/input_coverage.json`. If production is currently running with a missing input, fix that or drop the source from the spec first, or the next T−90m will fail.

- **F7 post_gw fails too (decided).** Remove the degrade paths in `automation/post_gw_lines.py` (`_DEGRADE`) and `automation/post_gw_inputs.py` (failed pulls logged and skipped). A missing plan, pointer, schema-invalid table or failed pull fails the post_gw job with a named error and an alert. Re-running after the fix re-scores the GW (post_gw is fingerprinted). Replay runs that lack live status flags (`status_flags_degraded` in `post_gw_replay.py`) also fail unless the replay spec does not declare those columns, following F4. Line isolation stays where one line's failure would hide another line's result, but the job still exits non-zero.

### G. Promotion policy

- **G1 Two tracks.**
  - *Correctness track:* a change that fixes a bug, with the regression test showing the bug, promotes on **non-inferiority** on its gate metric and guardrails. A buggy model is wrong whatever its RMSE says.
  - *Margins (open, recommendation):* one margin per metric in `configs/loop.yaml` (`non_inferiority_margin`), starting from the guardrail margins EvalSpecs already use: 0.001 for `brier_60` / `log_60` / `log_played` / `log_goal`, 0.002 for `log_haul`, and 0.005 for player RMSE (about 0.25% of RMSE ≈ 2.0). E1 applies: if the window cannot resolve the margin at 80% power, preflight refuses rather than running a test that cannot pass. Revisit the values after the first two correctness-track runs.
  - *Improvement track:* superiority on the target the change moves (`brier_60`, `log_goal`, `scoreline_logloss`, ...), with E1 binding. If no available window can detect a plausible effect, the change is not run; it is decided on non-inferiority plus written prior plausibility, or dropped.
- **G2 More power where honest.** Use the 2016-17..2020-21 vaastav back-history for levers that do not need newer data (OpenFPL comparisons excluded on its training seasons, AGENTS.md §6).
- **G3 Regularise current provisional flips.** File the `dc_layered_lgbm_minutes_v3` bug-fix flip, native MC and defcon-rate under the track they belong to, with their existing evidence.
- Rule change to `docs/eval-protocol.md` and `docs/design.md` §7.4: needs sign-off.

### H. Process

- **H1** AGENTS.md §2 "Bug → regression test" becomes "Bug → regression test + kind guard". PR template gains "Bug kind" (grain / meaning / calculation / workflow / statistics) and "Guard added".
- **H2** Issue labels `bug:grain`, `bug:meaning`, `bug:calc`, `bug:workflow`, `bug:stats`, so the counts show where the next guard pays off.

## Sequencing

Each row is one PR (≲200 non-test lines, AGENTS.md §4) unless marked as a series. Phase 1 changes no shared contract and can start now. Phase 2 is one design PR. Phase 3 implements what Phase 2 accepts.

| # | Phase | PR | Depends on | Sign-off |
|---|---|---|---|---|
| 1 | 0 | This proposal + docs map | — | review |
| 2 | 0 | H1 AGENTS.md + PR template; H2 labels | 1 | yes (AGENTS.md) |
| 3 | 1 | E1 + E4: power gate as error, `allow_underpowered` with verdict cap | — | no |
| 4 | 1 | E2: compute-or-refuse power estimate | 3 | no |
| 5 | 1 | E3 (spec-diff part) + E5 | 3 | no |
| 6 | 1 | ~~F6a: slate pre-predict check on `required_tables`~~. Folded into #30 (§Decisions 7): the gate waits for `data_sources` | — | decided |
| 6a | 1 | F7: post_gw fails instead of degrading (lines, inputs, replay) | — | decided |
| 7 | 1 | F6b: readiness checkpoint alert (T−24h / T−6h) | 30 | no |
| 8 | 1 | A1 guard test + allowlist of current joins | — | no |
| 9–15 | 1 | A1 series: `validate=` per package, shrinking the allowlist | 8 | no |
| 16 | 1 | C1 golden tests for scorers / metrics / gates (series) | — | no |
| 17 | 1 | C2 metamorphic tests (series) | — | no |
| 18 | 1 | D1 tiny-world builder | — | no |
| 19 | 1 | D2 CLI chain tests incl. T−90m missing-input failure (the missing-input case once #30 lands) | 18, 30 | no |
| 20 | 2 | Design PR: `docs/design.md` §4.4, §4.6, §5.2, §7.4 + `docs/eval-protocol.md` covering A2, A3, F1–F4, F6, F7, G1 (decisions recorded) | 1 | review |
| 21 | 3 | A2: grain meta-test + staged keys + entity keys | 20 | — |
| 22 | 3 | A3: `table()` latest-by-default, `history()`; migrate callers (series) | 21 | — |
| 23 | 3 | B1 description meta-test + xG-family descriptions (B2); B3 data dictionary | 20 | — |
| 25 | 3 | B4 accounting identities | 18 | — |
| 26 | 3 | F2: kind capability declarations, registration check | 20 | — |
| 27 | 3 | F1: `data_sources` schema + validation; `model_id` alias map | 26 | — |
| 28 | 3 | F1 migration: declare sources in `configs/models/*.yaml` (series) | 27 | — |
| 29 | 3 | F3: scoped `PITView` + read-set contract test | 27 | — |
| 30 | 3 | F4: coverage contract, `MissingDataError` (fit, predict and experiment preflight); F6 T−90m gate on `data_sources` turns on: pre-predict check, `on_missing: fail`, runbook + alert, slate-failed marker, drop the four shadow lines (§Decisions 7–9) | 28 | — |
| 31 | 3 | E3 data part: null / constant treatment inputs | 28 | — |
| 32 | 3 | F5 fallback audit, a few components per PR (series) | 29 | — |
| 33 | 3 | C3 differential, C4 prediction sanity | — | — |
| 34 | 3 | G1–G3 promotion tracks in loader / verdicts + regularise flips | 20 | — |

## Decisions (owner, 2026-12-06 and 2026-12-07)

| # | Question | Decision |
|---|---|---|
| — | T−90m on missing data | Fail. No fallback line, no degraded run (§F6) |
| 1 | `PITView.table()` latest-by-default with explicit `history()` (A3) | Yes |
| 2 | `data_sources` changes every `model_id` | One-time migration with an id alias map |
| 3 | Rename xG columns, or descriptions only (B2) | Descriptions only |
| 4 | Training / evaluation season lacks a declared source (F4) | Raise loudly; the person reformulates the experiment. No partial-coverage rule |
| 5 | post_gw degradation (F7) | Fail too |
| 6 | Non-inferiority margins for the correctness track (G1) | **The recommended values** (owner, 2026-12-07): 0.001 for `brier_60` / `log_60` / `log_played` / `log_goal`, 0.002 for `log_haul`, 0.005 for player RMSE; revisit after two runs |
| 7 | F6 before `data_sources` exists: patch the pre-predict check onto `required_tables` now (1a), or wait for F1 `data_sources` (1b) | **Wait for `data_sources`** (owner answer 1b). The T−90m gate turns on with F4 (#30); row 6 is folded into it |
| 8 | Shadow lines whose specs read sources the live build lacks (Understat ×2, `player_injuries`, `competition_fixtures`) | **Drop them** (owner answer 2b). Production specs declare `data_sources` without those four sources. `openfpl_h1`, `dc_v3_h1`, `dc_v2_h1` and `forecast_combine_h1` are removed from `production.yaml` `lines:` when the gate turns on |
| 9 | What post_gw (F7) does for a GW whose T−90m slate failed | **Slate-failed marker** (owner answer 4). The failed slate writes a write-once slate-failed marker per decision line (outside the pointer path, so a retry can still run). post_gw records "no decision this GW" for that line instead of failing every later GW (design §5.2) |
| 10 | Season bug in the minutes return feature | **Fixed in place** (owner decision 2026-12-06, exception to §5.2): no version bump |
| 11 | A *candidate* line's declared source is missing at T−90m | **Fail only that candidate** (owner, 2026-12-07): slate-failed marker for it; the primary still decides |
| 12 | `None` coverage floor | **Means "this phase does not read the source"** (owner, 2026-12-07); at least one floor is set |
| 13 | Production `model_id`s during the F1 migration | **Let them change through the alias map** (owner, 2026-12-07); no versioned copy or promotion |
| 14 | Power estimate in GHA experiments (E1 skipped silently) | **`experiment.yml` pulls the control line's backtest runs** (owner, 2026-12-07); E2 / E5 land on top |
| 15 | Chip-window snapshot over-count | **Fix it with the unpriced-first-step Free Hit crash, one PR** (owner, 2026-12-07); production chip windows change |
| 16 | C2 production findings: clean-sheet rescale, involvement dilution, Understat duplicates | **Fix all three in place** (owner, 2026-12-07; exceptions to §5.2 recorded with each fix) |
| 17 | Spearman definition in `metrics.summarise` | **Mean of per-GW Spearman**, matching intervals, gates and `forecast_scores` (owner, 2026-12-07) |

## Done when

- Guards are in place: join `validate=` guard with an empty allowlist; grain and description meta-tests; scoped `PITView` contract test over every registered spec; T−90m missing-input test; power and inert preflight errors.
- No model or feature code has an undocumented fallback.
- Every new bug-fix PR names its bug kind and the guard it added; the `bug:*` label counts are reviewed monthly.

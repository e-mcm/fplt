# OpenFPL ops runbook

[OpenFPL](https://github.com/daniegr/OpenFPL) (MIT) is an external points
benchmark. `fplt` calls it through `fplt.models.external.openfpl` as a
subprocess under `external/openfpl/`. Spec: `configs/models/openfpl_v1.yaml`.

OpenFPL is **opt-in** on `make compare-models` / `make eval-board` (not in
`CORE_MODELS`). Include it with `--with-openfpl` or `--openfpl-model-dir`.
A YAML `model_dir` other than the default checkout also opts it in. Only
seasons from **2024-25** onwards are valid.

## Setup

`configs/models/openfpl_v1.yaml` sets `params.model_dir` to
`external/openfpl/OpenFPL`. That path is gitignored. The first
`fplt predict --model openfpl_v1` (or any real score) sparse-clones
[daniegr/OpenFPL](https://github.com/daniegr/OpenFPL) into it and runs
`uv sync` in `external/openfpl/` when the runner venv is missing.

The ensemble is about 750MB, and some files approach GitHub's 100MB limit,
so it is not committed. `model_dir` must end up containing
`models/xscaler.save`. An empty `model_dir`, or a directory without that
file, raises. The runner does not fill in zeros.

Override the checkout for one compare / eval run without editing the YAML:

```bash
make eval-board SEASON=2024-25 ARGS='--with-openfpl --from-gw 1 --to-gw 1'
make compare-models SEASON=2024-25 ARGS='--with-openfpl'
# or: uv run fplt predict --model openfpl_v1 --season 2024-25 --gw 1 --horizon 1
```

## Season floor

OpenFPL was trained on **2020-21 through 2023-24**. Only evaluate on
**2024-25 onwards**. The adapter raises if `as_of` or a target gameweek is
earlier (`compare_from` in the YAML, default `2024-25`).

## Feature matrix

`fplt.models.external.openfpl_samples` builds the 228 OpenFPL xscaler columns
from PIT FPL + Understat tables and checks names via `OPENFPL_FEATURE_NAMES`.
The adapter attaches that map as each runner row's `features` object.
Team/opponent **Deep** and **PPDA** come from staged `understat_team_matches`
(league-page `teamsData`); without that table they stay 0.0. Fetch + ingest:

```bash
make fetch-understat SEASON=2024-25
# then ingest: uv run python -c \
#   "from fplt.data.understat import ingest_understat; ingest_understat()"
# (or let GHA ops-tick / understat workflow stage the table)
```

Keep OpenFPL out of the default compare/eval set until a real `model_dir`
smoke looks sane.

Deadline archives (`fplt archive-benchmarks`) write OpenFPL into the canonical
`benchmark_projections` table. Without `understat_team_matches`, those rows
are labelled `quality_flag=openfpl_degraded`.
See [`docs/benchmark-archives.md`](benchmark-archives.md).

## Known bias: over-prediction (model review, 2026-12)

The 2026-12-04 review found OpenFPL's mean xPts at 2.91 against an actual
2.11 on the decision pool (+0.7 to +0.8). The error was largest on zeros and
blanks. The 2026-12 investigation found **no adapter bug**. The bias belongs
to the OpenFPL ensemble, and the vaastav seasons' missing availability data
makes it larger. Evidence, from the published ensemble scored offline on the
local mirror (decision pool):

- **Inputs match OpenFPL's own samples.** For the four players in OpenFPL's
  published `data/samples.csv` (2024-25 GW38), the adapter reproduces every
  FPL-side 1/3/5/10 window exactly. The FPL-side 38-match windows differ,
  mostly by about one match. The league-rank columns also differ, but only
  the assistant-manager (`AM`) model reads them (`models/features.save`). Zero-minute rows count in the windows, as they do
  in OpenFPL's samples. The vaastav seasons hold one row per appearance, so
  `openfpl_v1` and `openfpl_v2` give the same output there.
- **Availability reaches the model.** `status player availability` is FPL's
  chance of playing as a fraction (this round first, then next round). A null
  chance falls back to the status and news. The adapter returns the runner's
  score unchanged. OpenFPL's `play.ipynb` uses availability only as an input
  and never multiplies the score by it afterwards, so the adapter should not
  either.
- **The vaastav seasons carry no chance of playing.** Every 2024-25 and
  2025-26 player is therefore at availability 1.0. Even hindsight
  availability (0 for every player who then did not play) only cuts the bias
  from +0.71 to +0.46 (9 sampled deadlines per season). With availability 0,
  the ensemble still predicts about 1.1 points for those players.
- **Live flags barely move it.** On 2026-27 GW4–12, with real FPL flags, the
  bias is +0.56. Forcing every flag to 1.0 gives +0.58. Only about 3% of pool
  rows are flagged.
- **The bias is a rotation effect.** On the players who played, the bias is
  only +0.08 to +0.20. On live data it grows as recent minutes fall: +0.08 for
  players averaging over 85 minutes in their last three matches, about +0.9
  for those averaging 1–60, and +1.0 for those on zero. The ensemble predicts
  close to points-if-he-plays and under-discounts rotation risk.
- **Missing Understat data is not the cause.** Filling player and team xG/xA
  from FPL's Opta `expected_*` columns only moves the bias from +0.71 to
  +0.64.

Treat OpenFPL as a benchmark with a known upward level bias. Do not compare
its mean xPts with the other lines' without saying so. A calibrated variant
would be a new model with its own spec (never an in-place edit of
`openfpl_v1`), and it is not built. Regression tests in
`tests/unit/test_openfpl_samples.py` and `tests/unit/test_openfpl.py` pin the
availability and zero-minute behaviour that the investigation ruled out.

## Smoke

```bash
uv run fplt predict --model openfpl_v1 --season 2024-25 --gw 1 --horizon 1
make eval-board SEASON=2024-25 ARGS='--with-openfpl --from-gw 1 --to-gw 1'
make compare-models SEASON=2024-25 ARGS='--with-openfpl --test-from-gw 1 --test-to-gw 1'
make ui
```

`fplt plan` raises when the ledger has no rows for that model and deadline,
when a horizon week is missing or all zero, or when a week covers fewer than
half the players. Predict before planning. Live predict also refuses to
record an all-zero frame.

Architecture notes: [`docs/design.md`](design.md) §7.4.

# scripts/

Standalone capture / bootstrap helpers. Prefer **`make …`** or **`uv run fplt …`** when a library CLI exists; use these when GHA or a thin stdlib job needs a script entrypoint.

| Script | Purpose | Typical invoke |
|---|---|---|
| `snapshot.py` | FPL API → write-once gzipped JSON (throttled) | `.github/workflows/snapshot.yml` |
| `fetch_understat.py` | Understat match + league teamsData | `make fetch-understat SEASON=…` |
| `fetch_api_football.py` | API-Sports `/injuries` | `make fetch-api-football SEASON=…` |
| `fetch_football_data.py` | football-data.co.uk E0 CSV | `make fetch-football-data SEASON=…` |
| `fetch_the_odds_api.py` | The Odds API EPL pre-match odds (needs `THE_ODDS_API_KEY`) | `THE_ODDS_API_KEY=… uv run python scripts/fetch_the_odds_api.py --out data/raw` |
| `fetch_overall_rank.py` | Overall-league points-at-rank | `make fetch-overall-rank` |
| `bootstrap_vaastav.py` | Capture vaastav → `raw/vaastav/captured_at=…` | `make bootstrap-vaastav` |
| `eval_board.py` | Multi-model ledger helper | `make eval-board SEASON=…` |
| `perf_report.py` | Rank `$FPLT_DATA_DIR/timing` hotspots | `make perf-report` |
| `pytest_profile.py` | Rank pytest case durations (CI-shaped JUnit) | `make pytest-profile` |
| `fit_profile.py` | One warm fit+predict: wall clock by region (coverage / pandera / table reads / remainder) with no profiler, `latest()` repeat counts, collects | `make fit-profile ARGS='<spec> --season … --gw …'` |
| `mc_bench.py` | Per-step MC micro-bench (§1.1) | `make mc-bench` |
| `check_workflow_timeouts.py` | Fail if any GHA job lacks `timeout-minutes` (ops-11) | `make check` / CI lint |
| `check_workflow_r2_environment.py` | Fail if a job reads `secrets.R2_` without `environment: r2` (#278) | `make check` / CI lint |
| `check_workflow_concurrency.py` | Fail if `ci.yml` cancels main runs or a scheduled workflow lacks concurrency (#305) | `make check` / CI lint |
| `check_workflow_action_pins.py` | Fail if any third-party GHA `uses:` is not SHA-pinned (#309) | `make check` / CI lint |
| `check_workflow_security_lints.py` | Run pinned `actionlint` + `zizmor` (fail on medium+) (#309) | `make check` / CI lint |
| `check_osv_scanner_gate.py` | Assert osv-scanner still detects the known-vulnerable fixture (#309) | `dependency-audit` workflow |
| `secret_rotation_reminders.py` | List due secret-rotation reminder issues (ops-11) | `.github/workflows/secret-rotation-reminder.yml` |
| `render_results.py` | Regenerate the results tables in `docs/results.md` from the experiment register (B2c); `--check` exits 1 when stale | manual after a register change (drift test in pytest) |
| `migrate_registers.py` | One-off: merge the v1 results registry and idea register into the one experiment register (B2c) | manual (already applied) |

## Invariants

- **Raw is write-once.** Never overwrite an existing capture path.
- Snapshot / fetch scripts must stay network-thin and fixture-testable; unit tests use `tests/fixtures/`, never live HTTP.
- Secrets (`FPLT_API_FOOTBALL_KEY`, etc.) come from env / `~/.config/fplt/env` — never argv, never commit.
- Cadence for GHA vs local: [`docs/design.md`](../docs/design.md) §8; operator steps in [`docs/ops-runbook.md`](../docs/ops-runbook.md).

## Agents

- Do not put business logic here that belongs in `src/fplt/` — workflows and CLI must call the library.
- Lint scope includes `scripts/` (`make check`).
- Runtime dependency equivalence (ops-12) lives in `fplt.automation.deps_equivalence`
  / `fplt deps-equivalence` + `.github/workflows/deps-equivalence.yml`, not here.

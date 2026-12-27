# Ops runbook

Operator playbook for live FPL planning alerts. Each **ops-NN** section is the
anchor an ntfy / SMTP message should name (see `fplt.automation.runbook`).
Issue list (archived): [`archive/proposals/ops-hardening-issues.md`](archive/proposals/ops-hardening-issues.md).
Cadence, local secrets, heartbeats, and secret inventory: sections below.

Urgency is always relative to the **next** staged deadline
(`gameweeks.deadline_time`). When in doubt, treat anything inside T−3h as
urgent.

---

## Alerts

### ops-01: Token expiry

| | |
|---|---|
| **Means** | `FPLT_FPL_API_TOKEN` is missing, unparseable, expired, or expires before the next deadline (or within the warn window). **`fplt apply --confirm`** needs a fresh JWT from the browser. Planning does **not**: with `FPLT_ENTRY_ID` set it uses `public_squad_state` (public entry / history / transfers + PIT prices) when the token is missing or `my-team` returns 401/403. |
| **Urgency** | **Urgent** if `exp` is before the next deadline or already past on a pre-deadline run **and** you intend to auto-apply. **Warning** if expiry is within ~3 days but after the deadline. |
| **Fix** | `uv run fplt auth from-browser --entry-id YOUR_ID` (or `uv run fplt auth set --token …`) |

Planning still runs when the token is dead (squad source `public` on the plan
manifest). Apply must be done by hand until refreshed. Check:
`uv run fplt auth status`.

### ops-02: No plan

| | |
|---|---|
| **Means** | Inside the pre-deadline window a production model still has no plan for this deadline (missed T−24h / T−6h checkpoint, or the T−3h catch-up retry failed). By T−2h this is the urgent alarm. |
| **Urgency** | **Urgent** at/after T−2h with no plan. **High** at T−3h (catch-up should already be firing). |
| **Fix** | `gh workflow run ops-tick.yml -f force_live=true` — or locally `make ops-catchup` / `uv run fplt ops-catchup` |

Confirm `configs/ops/production.yaml` has `live: true` on the `prod` tag
(and `OPS_PAUSE` is not `true`) before expecting GHA to plan. See
[Go live / pause](#go-live--pause).

### ops-02: Official slate missing

| | |
|---|---|
| **Means** | At/after T−60m the upcoming GW still has no write-once T−90m official slate pointers (`official/.../checkpoint=T-90m/line=<line>.json`). Often a cancelled / OOM ops-tick at T−90m that never alerted before (#373). |
| **Urgency** | **Urgent** — the official slate should already exist; apply / compare windows are closing. |
| **Fix** | `gh workflow run ops-tick.yml -f force_live=true` — or locally `make ops-catchup` / `uv run fplt ops-catchup`. Confirm the prior `ops-tick` run was not cancelled (runner shutdown / timeout). |

Write-once marker: `alarms/missing_official_slate.json` under the GW prefix.

### ops-03: Workflow failure

| | |
|---|---|
| **Means** | A scheduled or dispatched GitHub Actions job **failed or was cancelled** (runner OOM / shutdown, job timeout, manual cancel). The alert carries the workflow, job, result, and run URL — no log excerpts (public repo). |
| **Urgency** | **Urgent** if the failing / cancelled job is `ops-tick` / `ops-catchup` inside T−6h. Otherwise **high** until the next successful capture / tick. |
| **Fix** | Open the run URL in the alert, fix the cause, then `gh run rerun <run-id> --failed` (or re-dispatch the workflow). Cancelled runs with no failure step still need a fresh dispatch. |

Composite action: `.github/actions/notify-failure`.

### R2 upload failed: credentials missing on main

| | |
|---|---|
| **Means** | A job on `main` that writes or reads R2 saw empty `R2_*` / `DATA_BUCKET` and **failed** (no soft skip). Usually the job is missing `environment: r2`, or the `r2` environment secrets were rotated / deleted. Capture no longer dual-writes to the `snapshots` branch (#461) — a failed R2 upload means the capture is not durable until re-run. |
| **Urgency** | **Urgent** for `snapshot` / `ops-tick` inside T−6h. Otherwise **high** until the next successful upload. |
| **Fix** | Confirm the failing job sets `environment: r2`, then check Repo → Settings → Environments → `r2` has `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` (and repo variable `DATA_BUCKET`). Re-run: `gh run rerun <run-id> --failed` or `gh workflow run snapshot.yml`. The frozen `snapshots` branch is a read-only archive only (never deleted); do not resume branch publish. |

Soft skip of missing R2 credentials is allowed **only off `main`** (PR / feature branches). Lint: `scripts/check_workflow_r2_environment.py`.

### Tooling pins

| Tool | Version | Where |
|---|---|---|
| rclone | **1.76.0** | GHA: `.github/actions/install-rclone` (release zip + `SHA256SUMS` checksum). Laptop / VM: install the same version (`brew install rclone` then `rclone version`, or the [release zip](https://github.com/rclone/rclone/releases/tag/v1.76.0)). |

`push-raw` uses this pin (not apt). Bump the action default and this table together.

### ops-03: Heartbeat missing

| | |
|---|---|
| **Means** | healthchecks.io (or equivalent) did not receive a success ping within period + grace. Usually a disabled workflow, a hung job, or the 60-day public-repo schedule silence. |
| **Urgency** | **Urgent** for `fplt-ops-tick` / `fplt-snapshot` inside T−6h. Otherwise **high**. |
| **Fix** | `gh workflow enable <name>.yml` (then `gh workflow run <name>.yml` once) |

Heartbeat table and secrets: [Heartbeats and failure alerts](#heartbeats-and-failure-alerts-ops-03).
Do not add a keepalive workflow; heartbeats are the dead-man's switch.

### Source unavailable

| | |
|---|---|
| **Means** | A capture job reached the upstream but got an error / maintenance / empty-error page (Understat maintenance HTML, API-Football HTTP failure, football-data unreachable, vaastav git clone/pull failure). The run emits a GitHub `::warning::`, writes `status/<source>_unavailable.json` (consecutive counter on the rewritable `status/` prefix), and **does not** ping the heartbeat. After K consecutive unavailable runs (`configs/ops/capture_health.yaml`, default 3) the job exits non-zero and `notify-failure` fires. |
| **Urgency** | **Warning** while consecutive &lt; K (heartbeat miss is the dead-man's switch). **High** once ntfy fires (outage outlasted the threshold). |
| **Fix** | Open the workflow run annotation / logs. Confirm the upstream in a browser (Understat league page, API-Football status, football-data.co.uk, vaastav GitHub). Wait for the source to recover, or re-run once it is up: `gh workflow run understat.yml` (or `api_football` / `football_data` / `vaastav`). A successful capture resets the counter and resumes heartbeats. |

Inspect the counter: `rclone cat fplt:fplt-data/status/understat_unavailable.json` (same pattern for other sources).

**Known: Understat is unavailable from GHA (since 2026-12).** Both the league page and the `getLeagueData` JSON endpoint return maintenance HTML to GitHub-hosted runners (run 47368961157: `getLeagueData is a maintenance HTML response (league page is maintenance HTML too)`), most likely an IP-based block. Re-running does not help. `understat_player_matches` / `understat_team_matches` stay absent. No production decision spec declares them (step 30), so they do not degrade the build or fail curate; specs that declare them (`openfpl_v1`, `dc_layered_v2` / `_v3`) fail their F4 check. This is expected until a capture path Understat answers exists (for example a self-hosted runner, or a local capture uploaded to `raw/understat/`). Do not confuse this with healthy "nothing new" (exit 0 + heartbeat ping, no warning).

### Capture skipped (no credentials)

| | |
|---|---|
| **Means** | A capture job ran without its API key (`api_football` without `API_FOOTBALL_KEY` / `APISPORTS_KEY` / `FPLT_API_FOOTBALL_KEY`, or `the_odds_api` without `THE_ODDS_API_KEY`). It writes `status/api_football_unavailable.json` with `status: skipped_no_credentials` and `skipped_since`, prints a `::warning::`, exits 0 (green job), and **does not** ping the heartbeat. The first skipped run sends one ntfy (`fplt api_football skipped (no credentials)`); later skipped runs do not, and the healthchecks.io check goes down once. `player_injuries`, `competition_fixtures` and API-Football lineups stay empty, so curated builds lack those production inputs. |
| **Urgency** | **Warning.** Production lines run degraded (no injury feed) until the key is set. |
| **Fix** | Add the repo secret `API_FOOTBALL_KEY` (or `THE_ODDS_API_KEY`: free key from the-odds-api.com) under Settings → Secrets and variables → Actions, then `gh workflow run api_football.yml` (or `the_odds_api.yml`). A `the_odds_api` run that fails with `refused: HTTP 401` means a bad key; `HTTP 429` / `OUT_OF_USAGE_CREDITS` means the month's 500 credits are used (they reset monthly). A successful capture sets `status: ok`, resumes heartbeats and re-arms the alert. |

Inspect: `rclone cat fplt:fplt-data/status/api_football_unavailable.json`.

### API-Football refused the request (errors body)

| | |
|---|---|
| **Means** | API-Football answered HTTP 200 with a non-empty `errors` field and no rows: the key's plan does not cover the season (a free key only reaches 2022–2024), the daily quota is used up, or the key is invalid. The run logs `::error::season=<s> api_football refused: …` with the API's message, writes no raw file, marks `status/api_football_unavailable.json` unavailable, and **fails** (ntfy via `notify-failure`). Before this check the body was saved as a capture and the status said `ok`. |
| **Urgency** | **High** while it lasts: production runs without the injury feed. |
| **Fix** | Read the message in the run log. Plan: upgrade the API-Sports plan (same key keeps working). Quota: wait for the daily reset. Key: replace the `API_FOOTBALL_KEY` secret. Then `gh workflow run api_football.yml`. |

### vaastav stale

| | |
|---|---|
| **Means** | The weekly `vaastav.yml` capture found the upstream stalled: in season, its HEAD commit is older than `vaastav_stale_after_days` (`configs/ops/capture_health.yaml`, 8), or vaastav's latest GW for the season is behind the latest GW the FPL API marks `data_checked`. The job stays green ("nothing new" is a healthy capture), prints one `::warning::` per problem, and sends ntfy `fplt vaastav stale` on every weekly run while it lasts. If the run warns `vaastav freshness not checked`, the bootstrap-static fetch failed and nothing was compared. |
| **Urgency** | **Warning.** Every vaastav-backed staged row for the season (crowd `player_transfers`, per-GW prices, backfilled stats) stops growing until upstream resumes. |
| **Fix** | Check `https://github.com/vaastav/Fantasy-Premier-League/commits` for recent commits. Nothing to re-run on our side: the alert clears on the first weekly run after upstream catches up (`gh workflow run vaastav.yml` to check sooner). If upstream is abandoned, raise an issue to backfill those GWs from FPL API `event_live` / bootstrap captures. |

### Fixtures capture stale

| | |
|---|---|
| **Means** | Within T-24h of an FPL deadline, a `football_data.yml` run found no `fixtures.csv` capture in R2 newer than `fixtures_stale_hours` (`configs/ops/capture_health.yaml`, 6 h). ntfy `fplt football_data fixtures.csv stale` names the deadline and the newest capture. The 15-minute cron captures every 3 h plus at T-24h / T-6h / T-90m (`scripts/fetch_football_data.py --only-if-due`), so this means runs were delayed or dropped, or captures failed. The alerting run still tries to capture; each run that starts stale alerts again. |
| **Urgency** | **High before a deadline.** Without a fresh capture the next gameweek has no pre-match odds at T-90m: the market blends fall back to the model's own probabilities (WARNING `no usable match_odds for N/M fixtures` in the run log). |
| **Fix** | `gh workflow run football_data.yml` (captures `fixtures.csv` and E0 now), then check the run's `wrote …/fixtures.csv` line and `rclone lsf fplt:fplt-data/raw/football_data/season=<season>/fixtures/`. If the source is down see [Source unavailable](#source-unavailable). Curate stages the capture within 15 minutes. |

### Experiment proposer agent

| | |
|---|---|
| **Means** | `experiment-proposer.yml` (Tuesdays 10:23 UTC, or dispatch) runs a coding agent on the latest post-GW brief and context pack to write config-only proposals (`docs/agents/experiment-proposer.md`). It needs the repo secret `ANTHROPIC_API_KEY`. **Without it the job logs the notice `ANTHROPIC_API_KEY is not set; no proposer agent ran` and exits green**: no pull, no agent, no PR. It also skips, green, when there is no brief, when the GW already has `<season>-gw<N>-*.yaml` proposals, or when `bot/proposals-<season>-gw<N>` already exists. |
| **Urgency** | **Info.** Proposals can still be written by hand (or by a local agent) from the `experiment-proposal` issue. |
| **Fix** | To enable: add the repo secret `ANTHROPIC_API_KEY` (Settings → Secrets and variables → Actions, `r2` environment or repo level), then `gh workflow run experiment-proposer.yml`. Each run is capped by the `max_budget_usd` input (default 5). The job fails, rather than opening a PR, if the agent touches anything outside `configs/experiments/` or `fplt exp validate` fails, including `duplicate_content`: an arm repeats a register idea or an open proposal PR, whose proposal files the job copies to `$FPLT_DATA_DIR/open-proposals/`. CI does not start on its own for the bot PR; the job dispatches `ci.yml` on its branch (run it by hand if the checks are missing). To disable: delete the secret. |

### ops-04: Bad release

| | |
|---|---|
| **Means** | Ops is running a bad `prod` tag (failed smoke plan, freeze-window violation caught late, or a regression after promote). Rollback restores the previous immutable tag. |
| **Urgency** | **Urgent** before the next deadline if live plans are wrong. After kickoff, roll back before the next tick. |
| **Fix** | `gh workflow run release.yml -f ref=<previous-prod-tag>` (or locally `make release ARGS='--ref prod-YYYYMMDD-<sha>'`) |

Immutable history tags look like `prod-YYYYMMDD-<shortsha>`. List with
`git tag -l 'prod-*' | sort | tail`. Confirm the sha in plan
`code_sha.txt` / `metadata.json` after the rollback lands. Do not
force-push `main` to roll back ops — move `prod` only. Promote a new sha
the same way (`ref=main`); refused during freeze, on red CI, or when smoke
fails.

### ops-05: Apply policy

| | |
|---|---|
| **Means** | Transfer approval / veto path: T−6h plan needs a human yes (hits, chips, >2 transfers, kill switch), apply was skipped, post-apply squad mismatch, or a veto was recorded. |
| **Urgency** | **Urgent** between T−6h and the deadline if transfers still need applying. After the deadline, do not apply. |
| **Fix** | `uv run fplt apply --confirm` (after `uv run fplt auth status` is ok) |

Global kill: repo variable `FPLT_APPLY_KILL=1`. Policy lives in
`configs/ops/production.yaml` once ops-05 lands. Recommendation pushes for a
normal auto plan also point here / [`#recommendation`](#recommendation).

### ops-06: Quarantine

| | |
|---|---|
| **Means** | A new raw capture failed a sanity gate (player count, null share, fixtures, monotone deadlines, `data_checked` flip). Staging skips it; planning uses the last good capture. |
| **Urgency** | **Urgent** if the quarantine blocks the only pre-deadline capture inside T−6h. Otherwise **warning** (one alert per new failure type). |
| **Fix** | `uv run fplt data gates --since <iso-utc>` |

Thresholds: `configs/ops/data_gates.yaml`. Raw stays write-once; do not delete
the capture. Clear or accept quarantine only after understanding the gate.

### Data audit

| | |
|---|---|
| **Means** | `fplt data audit` (after every curate build) found a `fail` check in the staged store: too many copies per logical key, too many bootstrap / `event_live` captures per day, or a null / future / non-UTC `available_at`. The curate job fails; the build and pointer were already published. |
| **Urgency** | **Warning.** Readers that do not collapse copies give wrong numbers (#615 to #618); fix the capture or staging cause within a day. `warn` rows only annotate the run. |
| **Fix** | `uv run fplt data audit --data-dir <mirror> --out <scratch>` (`--now <iso-utc>` replays a past moment) |

Thresholds and the `ignore_before` cut for known history: `configs/ops/data_audit.yaml`.
The #609 recapture bug showed as about 96 captures a day on every check.
Since `STAGING_VERSION` 3 (D2) staging drops `player_fixture_stats` copies whose values did not change, so the `player_fixture_stats` copies and `event_live` rate checks count raw captures from curate's bucket listing (`status/data_audit/raw_event_live.parquet`, written by the same job). A local run without that file prints `using staged stamps` and only sees captures that changed something.

### Curate parity and restage

| | |
|---|---|
| **Means** | The weekly `curate-full.yml` rebuild produced different table shas from the build `status/curated/latest.json` names (ntfy `fplt curate parity`, one line per differing table). Separately, after a `STAGING_VERSION` bump the first incremental `curate.yml` run logs `staging_version=N, code has M; full restage` and copies all of `raw/` (as long as a weekly full run); the weekly run skips parity once for the same reason. |
| **Urgency** | **Warning.** The pointer is unchanged on a parity failure; live ops keep reading the last good build. |
| **Fix** | Read the differing tables in the alert. A side capture (understat / api_football / football_data) uploaded in the minutes before the full run can differ once; re-run `gh workflow run curate-full.yml`. A repeat means incremental and full staging disagree: compare `uv run fplt data curate --full` locally against the pointer build. |

### Curate side ingest degraded

| | |
|---|---|
| **Means** | Curate skipped a side-source file it could not stage (today: a football_data `E0.csv` / `fixtures.csv` naming a team missing from `configs/football_data/team_names.yaml`). The other tables still built and the pointer moved; only `match_odds` from that file is missing. One ntfy per new set of skipped files (`fplt curate side ingest degraded`); `status/curated/side_ingest.json` holds the lines. |
| **Urgency** | **Warning.** Live runs read the rest of the build; the market clean-sheet prior falls back for fixtures without odds. |
| **Fix** | Add the spelling → FPL team `code` under `teams` in `configs/football_data/team_names.yaml` ([`configs/football_data/README.md`](../configs/football_data/README.md)), merge, and let the next curate restage. |

### Production inputs missing

| | |
|---|---|
| **Means** | The curated build lacks (or has fewer than `min_rows` of) a table a production decision line reads: a decision spec's declared `data_sources`, or the planner / outcomes tables. The T-90m slate gate will then fail on it ([T-90m declared input missing](#t-90m-declared-input-missing)). One ntfy per new missing set (`fplt production inputs missing`); `status/curated/input_coverage.json` holds the per-table rows. |
| **Urgency** | **High** (urgent before a deadline). The build and pointer were published, then the curate job failed (`on_missing: fail`, on since the F6 gate, step 30). |
| **Fix** | `rclone cat fplt:fplt-data/status/curated/input_coverage.json`, then fix the source per table: `match_odds` ← `football_data.yml` (upcoming-GW odds come from its `fixtures.csv` capture, every 3 h plus T-24h / T-6h / T-90m; E0 has played matches only; see [Fixtures capture stale](#fixtures-capture-stale)); `understat_*` ← `understat.yml` ([Source unavailable](#source-unavailable)); `player_injuries`, `competition_fixtures`, API-Football lineups ← `api_football.yml` ([Capture skipped (no credentials)](#capture-skipped-no-credentials)); `predicted_lineups` ← lineup feeds. Thresholds: `configs/ops/input_coverage.yaml`. |

Each non-official predict / plan run (ad hoc, replay) that read a build lacking its spec's inputs carries the manifest tag `missing_inputs` (comma-separated tables) and logs a WARNING: `jq .tags.missing_inputs runs/run=<id>/manifest.json`. Official runs never carry it: the slate gate fails instead.

### T-90m declared input missing

| | |
|---|---|
| **Means** | The slate gate (`fplt.automation.slate_gate`, F6, design §5.2) found a source that a decision line's spec declares (`data_sources`) below its F4 floor for this deadline. The alert names line / table / column / season / GW / coverage / floor. **T-90m** (official slate): a failing **primary** writes no predict, plan, PMF or pointer for any line, writes `official/season=<s>/gw=<n>/checkpoint=T-90m/slate_failed=<line>.json` for every decision line, and fails the job; a failing **candidate** gets its marker and is skipped, the rest of the slate runs, and the job fails at the end. **T-24h / T-6h / T-30m**: alert only, the job stays green, and a failing primary is not planned at that checkpoint. Mid-week ad hoc runs and the pre-deadline refresh only log a WARNING and retry on the next tick. |
| **Urgency** | **Urgent** at T-90m for the primary: no team decision until fixed (ops-tick retries the slate every tick until the deadline; only the first failure alerts). **High** at T-24h / T-6h. **Warning** for a candidate. |
| **Fix** | Fix the named table's source (per table: [Production inputs missing](#production-inputs-missing); upcoming-GW `match_odds` come from football_data `fixtures.csv`, see [Fixtures capture stale](#fixtures-capture-stale)), let curate publish a new build, then `gh workflow run ops-tick.yml -f force_live=true`. A pointer written later supersedes the marker; post_gw scores a GW that keeps only the marker as "no decision" for that line, and catch_up skips it (one WARNING per tick) instead of re-predicting it. There is no fallback spec and no degraded run: to stop declaring a source, change the spec's `data_sources` in a reviewed PR. **2026-27 `match_odds` predict coverage is waived** (`configs/ops/coverage_waivers.yaml`, owner decision 2026-12-14): that season has no deadline-visible odds, so a missing-odds row does not fail the tick. Remove the season from the file when the odds exist. A failure on any other table or season is still real. |

### ops-07: Season rollover

| | |
|---|---|
| **Means** | Preflight failed for a new season (missing scoring/chips YAML, unmapped teams/players, ModelSpec load error, or dry-run plan failure). Also the weekly in-season unmapped-player watch. |
| **Urgency** | **Blocking** before GW1. During the season, **warning** until id maps are patched. |
| **Fix** | `uv run fplt preflight --season YYYY-YY` |

Then `uv run fplt idmap suggest --source understat` (or `api_football`) and
review the candidate PR. Full checklist: [`#season-rollover`](#season-rollover).

### ops-08: Weekly report

| | |
|---|---|
| **Means** | Post-GW decision scoring finished (or failed). Summary is the weekly regret / captaincy / hit-payback screen. |
| **Urgency** | **Info** after `data_checked`. **Warning** only if report generation failed for a checked GW. |
| **Fix** | Re-run the post-GW report job (once wired) or regenerate `reports/gw=<n>/weekly.md` from the ledger |

Idempotent: a rerun must not double-notify.

### Post-GW input failed

| | |
|---|---|
| **Means** | `ops-tick` failed with `PostGwFailedError` (F7: post_gw fails instead of degrading). Each `post_gw input failed: line=… season=… gw=… source=…` line names one input: `pointer` (a checked GW from the line's first pointer on has neither a pointer nor a `slate_failed=<line>.json` marker, while some other line does have a T−90m record for that GW, or the pointer is unreadable), `slate_failed` (that marker is unreadable), `plan` (the pointed plan run is unreadable or has no step-0 rows), `player_fixture_outcomes` (no outcomes for that GW), `DecisionSchema` (plan rows fail the schema) or `gameweeks`. The rest of the tick, checkpoints included, already ran. A failed candidate line is left out of that GW's run, which is still written for the other lines; a failed primary line writes no run, so every tick retries it. ntfy for a successful post_gw run goes out only for the latest data-checked GW. |
| **Urgency** | **Warning.** Decisions are not affected; that GW's line comparison is incomplete until fixed. |
| **Fix** | Pull the named pointer / run (`uv run fplt data pull --official`) and inspect it. Restore a missing plan run from the data bucket. Post_gw is fingerprinted on the GW's pointers, so a fixed pointer re-scores the GW on the next tick; a fix that leaves the pointers unchanged (a restored plan run) needs a `POST_GW_ANALYSIS_VERSION` bump to re-score already-written GWs. A GW whose T−90m slate failed for a line is **not** a failure: the failed slate wrote `official/season=<s>/gw=<n>/checkpoint=T-90m/slate_failed=<line>.json` (reason, missing tables, time), and post_gw skips that line for that GW as "no decision" (INFO log, manifest tag `no_decision`). A gap with no marker, while some other line has a T−90m pointer or marker for that GW (a pointer lost from the bucket, or a slate that failed before this line's marker was written), still fails every later GW for that line: restore the pointer if it exists; if the slate really failed, the owner may write the marker once with `fplt.store.official.write_slate_failed_markers` (reason saying why) and push that checkpoint (`fplt.store.push.push_official`). Never write a marker for a GW whose decision was made. A T−90m directory with no line pointer and no marker for any line is the slate job dying before it wrote (GW15 2026-27: `match_odds` coverage, deadline then passed). post_gw scores the latest earlier plan checkpoint (`T-6h` when that was the last plan that landed). The file is a plan-checkpoint marker and names no run; the plan is the newest succeeded one for that line that finished before the marker was written. A candidate with no earlier plan is skipped for that GW. The primary still fails the tick when it has no earlier plan either. |

### Post-GW replay backfill (#40)

| | |
|---|---|
| **Means** | Season-to-date forecast scores rest on few live GWs because live post_gw history starts with the first official T−90m pointers (GW13 2026-27). A replay fills earlier GWs with forecast-only post_gw runs (`source=replay`). |
| **Urgency** | **Info**, run once by the owner (agents cannot write `fplt-data`). |
| **Fix** | `gh workflow run post-gw-replay.yml -f season=2026-27 -f gws=1-12 -f spec=dc_layered_lgbm_minutes_v4` (spec = the production primary). It shares the `ops` concurrency group and ops-state cache with ops-tick, and it is idempotent: replayed GWs are skipped. GW1–10 2026-27 are tagged `degraded_inputs=player_status_flags`, because there were no live news or chance flags. Design: `docs/proposals/post-gw-replay-backfill.md`. |

### ops-09: Model drift

| | |
|---|---|
| **Means** | Live rolling RMSE / event Brier for the production model sat outside the backtest band for *k* consecutive checked gameweeks. Alert only — no auto model switch. |
| **Urgency** | **Warning** mid-season. Escalate to a promote-eval before the next `prod` move if drift persists. |
| **Fix** | Open the drift report / ledger window, then run a promote-eval before changing `configs/ops/production.yaml` |

Governance: production ModelSpecs are immutable; a change needs a new spec
name plus a linked promote-eval `run_id`.

### Model health

| | |
|---|---|
| **Means** | `fplt model-health` (B7) found the production model worse than a configured challenger (default `lgbm_direct_v2`, `ep_next_v1`, `archive:ep_next`). The season-to-date paired squared-error gap sat beyond `k` standard errors for `m` consecutive scored gameweeks (defaults 3 and 4). It alerts once per episode (`alerts_sent.json` next to the reports). Alert only: no auto model switch. |
| **Urgency** | **Warning.** A standing regression, not an outage. Look before the next `prod` move. |
| **Fix** | `uv run fplt model-health --season <s>`, then read `status/model_health/season=<s>/summary.md` (per-GW gap, calibration by position). Act through a promote-eval / experiment, never by editing `configs/ops/production.yaml` directly. |

Settings: `configs/ops/model_health.yaml`. `ops-tick` runs the board after each new post_gw run, first retro-predicting `post_gw_predict` challengers (`benchmark` runs) for the checked GW. A failure there is logged as `ops_tick: model health failed (non-fatal)` and never blocks the tick. The board reads the scored ledger. A challenger with no paired rows is listed as missing: it has no live or backtest predictions for that season. Use `--from-gw` / `--to-gw` to look at a window, and `--output-dir` to write reports somewhere else.

### ops-10: Status

| | |
|---|---|
| **Means** | `fplt status` / `status.json` reports a hard problem (stale capture, missing plan, expired token, active quarantine, last error). Written each ops tick to R2. |
| **Urgency** | Follow the nested field (token → ops-01, quarantine → ops-06, …). |
| **Fix** | `uv run fplt status --json` |

Use the public/private field split; never put squad secrets in the public copy.

### ops-11: Secret rotation

| | |
|---|---|
| **Means** | Scheduled reminder that an ops secret (R2 token, API-Football key, …) is due for rotation within ~7 days, or a workflow job is missing `timeout-minutes`. |
| **Urgency** | **Warning** until rotated. Not deadline-coupled unless the secret is already failing live jobs. |
| **Fix** | Rotate the named secret in GitHub / Cloudflare / API-Sports, then update the repo secret |

Inventory and cadence: [Secret inventory](#secret-inventory-ops-11).

### Suspected secret leak (public Actions logs)

| | |
|---|---|
| **Means** | A credential (FPL JWT, R2 key, API-Football key, ntfy URL, SMTP password, …) or a derived form (`Bearer …`, URL-encoded, remote git URL with token) appeared in a public workflow log, issue comment, or pasted debug output. |
| **Urgency** | **Urgent**. This is a public repo; treat exposure as already public. |
| **Fix** | 1. **Rotate** the leaked credential immediately (Cloudflare R2 token, API-Sports key, ntfy topic, SMTP password, and/or refresh `FPLT_FPL_API_TOKEN` via `uv run fplt auth from-browser`). 2. Update GitHub Actions secrets / `~/.config/fplt/env` / Modal in the same window. 3. **Purge logs**: delete or re-run the offending workflow run so the public log is gone (`gh run delete <run-id>` when available; otherwise contact GitHub support for log deletion). 4. Bump `next_due` in `configs/ops/secret_rotation.yaml` for the rotated family. 5. Confirm `fplt.utils.logging` redaction and workflow `::add-mask::` still cover the derived forms you used. |

Never paste raw secrets into issues, PR comments, or `set -x` shell traces. Lint: `scripts/check_workflow_secret_xtrace.py`.

### ops-12: History guard

| | |
|---|---|
| **Means** | Staged training history at the next deadline is thinner than `min_prior_seasons` in `configs/ops/production.yaml`, or a `data_checked` current-season gameweek has no `player_fixture_stats` (a GW that is `finished` but not yet `data_checked` is not required: its `event/{gw}/live` is only captured once checked). Usually `raw/vaastav/` was never captured into R2, or the weekly vaastav job is behind. Ops aborts before catch-up / official pointers. |
| **Urgency** | **Urgent** before the first live run and inside T−6h. Otherwise **high** until history is restored. |
| **Fix** | Confirm `rclone lsf fplt:fplt-data/raw/vaastav/ -R \| head` shows captures, then `gh workflow run vaastav.yml -f full=true` once (owner). Re-run `gh workflow run ops-tick.yml -f force_live=true` after staging sees ≥ `min_prior_seasons` prior seasons. |

### Dependency audit / CodeQL finding (#309)

| | |
|---|---|
| **Means** | `dependency-audit` (osv-scanner) failed a PR for a **new** vulnerability vs the base branch, the weekly full scan uploaded findings to **Security → Code scanning**, or CodeQL reported a Python alert. |
| **Urgency** | **High** for a PR gate (blocks merge). **Warning** for weekly / Code Scanning backlog until triaged. |
| **Fix** | 1. Open the failed check / Code Scanning alert. 2. Prefer upgrading the locked package (`uv lock --upgrade-package <name>` then `uv sync`). 3. If the finding is accepted (no fixed release, false positive, or risk accepted), add `[[IgnoredVulns]]` to `osv-scanner.toml` with `id`, `reason`, and optional `expires`, or dismiss the CodeQL alert with a reason. 4. Re-run the workflow. |

PR scans only fail on **newly introduced** vulns (reusable-pr workflow). Weekly scans report the full baseline without failing `main`. The intentional fixture under `tests/fixtures/security/vulnerable/` is ignored in repo-wide scans via a local `osv-scanner.toml` `PackageOverrides`; `scripts/check_osv_scanner_gate.py` still proves the scanner fails on that pin. Owner must enable GitHub **Dependabot alerts**, **secret scanning**, and **push protection** in repo settings (not automated here).

### ops-13: Performance regression

| | |
|---|---|
| **Means** | Nightly `bench.yml` found a tracked phase (fit / predict / plan / mc-bench / pytest) more than X% slower than the rolling median baseline for K consecutive nights (`configs/ops/bench.yaml`). Ops ticks may also WARN in the Actions step summary when `total_s` exceeds `ops_budget_pct` of the job timeout. |
| **Urgency** | **Info** — timing never fails PRs. Escalate if an ops tick is approaching its workflow timeout before a deadline. |
| **Fix** | 1. `uv run fplt perf-report --trend --lab-dir <lab-mirror>` (or read `fplt-lab/bench/date=*/results.json`). 2. Confirm a real step-change vs shared-runner noise. 3. Profile (`fplt perf-report`, `make mc-bench`, `make pytest-profile`) and fix, or let quieter nights refill the baseline window. |


---

## Recommendation

Informational plan push from `ops-tick` / `ops-catchup`
(`notify_recommendation`). Not a failure alert.

| | |
|---|---|
| **Means** | A new production plan `report.md` was pushed to ntfy/SMTP, with a this-GW leaders block in front: top 5 players per position by xPts and by P(haul), the 5 fixtures with the biggest expected-goals gap, and the 5 sides most likely to keep a clean sheet. |
| **Urgency** | **Info**. Escalate via [#ops-05-apply-policy](#ops-05-apply-policy) when the plan needs approval or apply. |
| **Fix** | Read the report under `$FPLT_DATA_DIR/plans/…/report.md` (no command required) |

---

## Go live / pause

Ops ticks on GitHub Actions are gated by the checked-out `prod` commit's
`configs/ops/production.yaml` (`live:`), not by a repo variable (#439).

| Action | How |
|---|---|
| **Go live** | Merge a PR that sets `live: true`, then move the `prod` tag (`gh workflow run release.yml -f ref=main` / `make release`). Scheduled ticks start planning once runners check out that tag. |
| **Emergency stop** | Set repo variable `OPS_PAUSE=true`. The next tick/catchup gate exits soft (no deps install) even when `live: true`. Clear the variable (or set anything other than `true`) to resume. |
| **Manual override** | `gh workflow run ops-tick.yml -f force_live=true` (or ops-catchup) runs even when `live: false` or `OPS_PAUSE=true`. |

Scaffolding / dry runs stay green when `live: false` and `OPS_PAUSE` is unset:
the gate step sets `enabled=false` and skips planning. Local `make ops-tick` /
`make ops-catchup` always run against `$FPLT_DATA_DIR` (no gate).

After #439 merges, the legacy `OPS_LIVE` variable is unused and can be deleted
from repo settings.

---

## Season rollover

Pre-season checklist (ops-07). Run before (and weekly during) a new season.

1. **Scoring + chips** — add `configs/scoring/<season>.yaml` and
   `configs/chips/<season>.yaml` from the official rules (copy the prior
   season and edit).
2. **Team id maps** — for every promoted / returning club, add entries to
   `configs/understat/id_maps.yaml`, `configs/api_football/id_maps.yaml`, and
   `configs/football_data/team_names.yaml` (FPL **codes**, not season-local
   ids). See those READMEs.
3. **Preflight** — after the first post-launch capture is staged:

   ```bash
   uv run fplt preflight --season 2027-28
   ```

   Checks scoring/chips, all 20 teams mapped per source, unmapped-player
   share, GW1 deadline, production ModelSpecs, and a dry-run plan probe.
4. **Player id maps** — suggest high-confidence joins (review PR; never
   auto-merged):

   ```bash
   uv run fplt idmap suggest --source understat --season 2027-28 \
     --out /tmp/understat-candidates.yaml
   uv run fplt idmap suggest --source api_football --season 2027-28 \
     --out /tmp/api-football-candidates.yaml
   ```

   Open a PR that merges only the `high_confidence_players` fragment into the
   matching `id_maps.yaml`. Re-run preflight until unmapped share is under
   the threshold in `configs/ops/preflight.yaml`.
5. **Weekly** — re-run `fplt preflight --season …` during the season to catch
   new signings and loans.
6. Confirm GW1 `deadline_time` in staged `gameweeks` and that `prod` points at
   a green release outside the freeze window.

---

## View this week on the laptop

After official predict/plan runs land in `fplt-data` (ops-tick / M5), pull them
onto the Mac and open the UI. Needs owner R2 creds in `~/.config/fplt/env`
(`FPLT_R2_ACCOUNT_ID`, `FPLT_R2_ACCESS_KEY_ID`, `FPLT_R2_SECRET_ACCESS_KEY`,
`FPLT_DATA_BUCKET=fplt-data`) and rclone at the pinned version above.

```bash
# Latest GW with a primary T-90m pointer (prints predict/plan run ids)
uv run fplt data pull --official latest

# Newest manual-* preview (run_now) or newest pointer of any checkpoint
uv run fplt data pull --official --checkpoint manual
uv run fplt data pull --official --checkpoint latest

# Or a specific slate
uv run fplt data pull --official --gw 14 --season 2026-27
uv run fplt data pull --official --gw 14 --checkpoint T-24h --line v4_h5

uv run fplt ui
```

The This-week header shows the checkpoint id. Default selection is the newest
pointer of any checkpoint for the latest GW, unless that GW has an
`applied.json` (then the applied line wins).

Idempotent (`--immutable`): a second pull downloads nothing. Missing
`FPLT_R2_*` fails loudly (no soft skip). Spec:
[`archive/proposals/weekly-ui-milestone.md`](archive/proposals/weekly-ui-milestone.md) §3.2.

### On-demand preview (`run_now`)

Before the first T−* checkpoint (or after news mid-week), dispatch a preview
slate that writes write-once pointers under
`official/…/checkpoint=manual-<UTC stamp>/` for every production line — same
predict / plan / points PMF shape as T−90m, but **no** T−* markers, **no**
`applied.json`, and **no** recommendation ntfy.

```bash
# live: true on prod already, or force_live when scaffolding / paused
gh workflow run ops-tick.yml -f run_now=true -f force_live=true

# After the run finishes:
uv run fplt data pull --official --checkpoint manual
uv run fplt ui
```

Locally: `uv run fplt ops-tick --run-now` (same library path). Two dispatches
produce two distinct `manual-*` stamps (second-resolution). Unchanged curated
fingerprints (#346 skip-if-done) reuse the prior run and still write a new
manual pointer.

### Preview an ad-hoc / pre-checkpoint run

When there is no official pointer yet (or you want a specific lab / data run
id from `status/status.json` `last_plans` / the catalog), pull by run id.
Tries `fplt-data` then `fplt-lab`; only complete runs (`_SUCCESS`) are
accepted. Defaults: `--with-parent` on for plan runs, `--with-build` on
(curated UI tables for the run's `build_id`).

```bash
# Find run ids in the data + lab catalogs (newest first; read-only)
uv run fplt data runs --run-type predict --spec dc_layered_v4_native \
  --season 2025-26 --min-as-of 20 --min-horizon 3
# … keep the newest per (spec, season, horizon) and pull those runs
uv run fplt data runs --run-type predict --spec dc_layered_v4_native \
  --season 2025-26 --latest --pull

# Plan run + its parent predict run + curated players/teams/fixtures/…
uv run fplt data pull --run r_20261207T005400Z_eb6456

# Predict-only, or skip parent / build
uv run fplt data pull --run r_20261207T005327Z_d313e7 --no-with-parent
uv run fplt data pull --run r_20261207T005400Z_eb6456 --no-with-build

uv run fplt ui
```

Needs the same R2 env as `--official`, plus `FPLT_LAB_BUCKET=fplt-lab` for
lab runs. Idempotent (`--immutable`). Missing from both buckets or incomplete
fails loudly.

---

## Run a gameweek by hand

Total-outage fallback when GHA / heartbeats are down. Same path as
[`next-gw-actions.md`](next-gw-actions.md) (live squad) or
[`blank-week-prod-plan.md`](blank-week-prod-plan.md) (empty draft).

```bash
# 0) Secrets + token (deadline morning)
uv run fplt auth from-browser --entry-id YOUR_ID
uv run fplt auth status

# 1) Pull latest raw / restage / side feeds / catch up plans
make ops-catchup
# or: uv run fplt ops-catchup

# 2) If catch-up cannot plan, resolve next deadline and plan explicitly
MODEL=$(uv run python -c "from fplt.automation.production import load_production_ops; print(load_production_ops().models[0])")
# set SEASON / GW from resolve_as_of (see next-gw-actions.md) — do not reuse README examples
uv run fplt predict --model "$MODEL" --season "$SEASON" --gw "$GW" --horizon 3
uv run fplt plan    --model "$MODEL" --season "$SEASON" --gw "$GW" --horizon 3

# 3) Read week-1 actions
# $FPLT_DATA_DIR/plans/<model_id>/as_of=<season>_gwNN_h03/report.md

# 4) Apply only when you intend to POST
make apply SEASON=$SEASON GW=$GW MODEL=$MODEL HORIZON=3           # dry-run
make apply SEASON=$SEASON GW=$GW MODEL=$MODEL HORIZON=3 CONFIRM=1 # POST
```

If only GHA is down but the laptop is fine, `make ops-tick` is the lighter
refresh inside the 3-hour window. Design §8 covers GHA + CLI cadence.

---

# Cadence and secrets

## Local secrets (`~/.config/fplt/env`)

Production orchestration is **GitHub Actions** plus the **`fplt` CLI**
(`docs/design.md` §8). Laptop / VM secrets load from `~/.config/fplt/env`
(mode `600`) or `$FPLT_ENV_FILE` via `fplt.settings.Settings` — never from a
committed file.

Canonical commented list: repo-root [`.env.example`](../.env.example). Copy
that file to `~/.config/fplt/env` when bootstrapping, then edit. Prefer the
CLI for the live-team token (never paste `FPLT_FPL_API_TOKEN` into the repo
`.env`):

```bash
uv run fplt auth from-browser --entry-id YOUR_ID   # local Chrome/Firefox localStorage
# optional alerts still go in the same file:
mkdir -p ~/.config/fplt
chmod 600 ~/.config/fplt/env
# edit: set FPLT_NTFY_URL and/or SMTP_* (token/entry already set by fplt auth)
```

### What to set

| Variable | Purpose | Required? |
|---|---|---|
| `FPLT_ENTRY_ID` | FPL manager entry for live squad plans | For live team |
| `FPLT_FPL_API_TOKEN` | Bearer token from `x-api-authorization` (selling prices / FT) | For authenticated my-team |
| `FPLT_API_FOOTBALL_KEY` | API-Sports key for injuries fetch/stage | For `make fetch-api-football` / GHA |
| `FPLT_PRODUCTION_MODELS` | Comma-separated live model specs (overrides `configs/ops/production.yaml`) | Optional |
| `FPLT_PLAN_HORIZON` | Automation plan horizon (overrides ops YAML; CLI still uses `DEFAULT_PLAN_HORIZON`) | Optional |
| `FPLT_NTFY_URL` | ntfy topic for failure + recommendation alerts | Optional |
| `FPLT_SMTP_HOST` | SMTP host for recommendation email | Optional\* |
| `FPLT_SMTP_PORT` | SMTP port (default `587`) | Optional |
| `FPLT_SMTP_USER` / `FPLT_SMTP_PASSWORD` | SMTP auth | Optional |
| `FPLT_SMTP_FROM` / `FPLT_SMTP_TO` | Envelope addresses | Optional\* |
| `FPLT_SMTP_USE_TLS` | STARTTLS before login (default `true`) | Optional |

\* Email sends only when `FPLT_SMTP_HOST`, `FPLT_SMTP_FROM`, and `FPLT_SMTP_TO`
are all set; otherwise that channel is a no-op (same as missing ntfy).

After a successful pre-deadline / checkpoint plan, recommendation `report.md` is
pushed when ntfy and/or SMTP are configured. Workflow failures POST to
`FPLT_NTFY_URL` / `NTFY_URL` when set.

### Post-travel / downtime catch-up

When scheduled ops ticks missed checked gameweeks, drain the backlog:

```bash
make ops-catchup
# equivalent: uv run fplt ops-catchup
```

Order: fetch `snapshots` → restage FPL (+ vaastav if present) → Understat and
API-Football ingest → `catch_up` for every checked GW still missing a production
plan → print counts / pending GWs and `fplt auth status`. Refresh the live token
first if plans should use your squad (`uv run fplt auth status`).

Optional flags via `ARGS`, e.g. `make ops-catchup ARGS='--no-notify'`. Regular
cadence remains GHA `ops-tick` / `make ops-tick`.

## GHA ops-tick / ops-catchup (foundation)

| Workflow | Trigger | Command |
|---|---|---|
| `.github/workflows/ops-tick.yml` | cron `7,22,37,52 * * * *` + `workflow_dispatch` | `fplt ops-tick` (from `prod`) |
| `.github/workflows/ops-catchup.yml` | `workflow_dispatch` | `fplt ops-catchup` (from `prod`) |
| `.github/workflows/release.yml` | `workflow_dispatch` | move `prod` (CI + freeze + smoke) |

Both ops workflows share `concurrency: group: ops` (no overlapping ticks) and
check out the moving **`prod`** tag via `.github/actions/checkout-prod` (falls
back to the default branch when the tag is missing). Capture uploads to
R2 only; the `snapshots` branch is a frozen read-only archive (#461).
`ops-tick` is deadline-aware (ops-02):
`due_checkpoints` drives T−24h / T−6h / T−90m / T−30m plan+refresh windows
(missed minutes catch up on the next tick; apply at T−90m is stubbed until
ops-05). The no-plan alarm retries at T−3h and sends an urgent ntfy at T−2h
when any production model still lacks a plan. At T−60m an urgent ntfy fires
when the T−90m official slate pointers are still missing
(`alarms/missing_official_slate.json`). Checkpoint / alarm completion is
derived from write-once markers under `official/season=<s>/gw=<gw>/` (not a
mutable state file). Alerts jobs notify on main-job `failure` **or**
`cancelled` (heartbeat stays success-only).

**Promote / roll back `prod`:** `gh workflow run release.yml -f ref=main` (or
`make release ARGS='--ref …'`). Refused during the freeze window, on red CI, or
when smoke fails. Rollback: `ref=prod-YYYYMMDD-<sha>`. See
this runbook.

**Live gate (#439):** `configs/ops/production.yaml` on the checked-out `prod`
tag must have `live: true` before a scheduled tick plans on GitHub-hosted
runners. Repo variable `OPS_PAUSE=true` is the emergency stop (overrides
`live` immediately). Manual dispatch can pass `force_live=true` (overrides
both). Locally, `make ops-tick` / `make ops-catchup` always run against
`$FPLT_DATA_DIR`.

**Secrets / vars (in addition to capture R2 secrets):**

| Name | Kind | Purpose |
|---|---|---|
| `OPS_PAUSE` | variable | `true` to stop all scheduled ops ticks immediately |
| `DATA_BUCKET` / `LAB_BUCKET` | variable | R2 bucket names |
| `FPLT_ENTRY_ID` / `FPLT_FPL_API_TOKEN` | secret | live squad (optional) |
| `FPLT_NTFY_URL` | secret | recommendation push from the tick |
| `HC_PING_URL_OPS_TICK` / `HC_PING_URL_OPS_CATCHUP` | secret | heartbeats (ops-03) |
| `HC_PING_URL_AUTH_CHECK` | secret | daily token monitor heartbeat (ops-01) |
| `NTFY_URL` | secret | failure alerts (same as capture) |

Daily token monitor: `auth-check.yml` runs `fplt auth check --allow-missing`
(`17 8 * * *`). Missing secret soft-skips; expired / warn / malformed exits
non-zero and notifies. Live `ops-tick` runs the same check before planning and
keeps producing plans with an `apply manually: token expired` banner when the
JWT is already dead.

```bash
gh workflow run ops-tick.yml -f force_live=true
gh workflow run ops-catchup.yml -f force_live=true -f no_notify=true
```

## Heartbeats and failure alerts (ops-03)

Every scheduled workflow (`snapshot`, `understat`, `api_football`,
`football_data`, `ops-tick`, `secret-rotation-reminder`,
`auth-check`, nightly `ci.yml`) plus dispatch-only `ops-catchup` pings a
dead-man's switch on success and POSTs a short ntfy alert on failure.
Capture / ops schedules declare `concurrency` with `cancel-in-progress: false`
so cron + dispatch queue instead of racing (#305). CI cancels only superseded
PR runs — never `main` / schedule / dispatch.

Missing `HC_PING_URL_*` / `NTFY_URL` secrets are a **soft skip** (log and exit
0). Missing `R2_*` secrets / `DATA_BUCKET` on capture `push-raw` **soft-skips
only off `main`** (PR / feature branches); on `main` the job **fails** so
`notify-failure` fires (#278). Capture heartbeats ping only when
`push-raw` reports `uploaded=true`. `R2_*` live in the Actions environment
named `r2` — every job that reads them must set `environment: r2` (lint:
`scripts/check_workflow_r2_environment.py`).

### Composite actions

| Action | When | What |
|---|---|---|
| `.github/actions/heartbeat` | `alerts` job when the main job succeeded | `curl` the check's ping URL |
| `.github/actions/notify-failure` | `alerts` job when the main job failed | ntfy POST with workflow, job, and run URL (no log excerpts) |
| `.github/actions/push-raw` | capture jobs after raw write | pinned rclone copy+check to R2; soft-skips off main when secrets unset; fails on main; `uploaded=true` only after success |

`alerts` is a separate job (`needs: <main>`, `if: always()`) with a fresh
checkout. Capture jobs stay on the workflow ref (R2 upload only; no branch
publish — #461).

### Repo secrets (never log these)

| Secret | Purpose |
|---|---|
| `NTFY_URL` | ntfy topic URL for failure alerts (same topic healthchecks.io should use) |
| `HC_PING_URL_SNAPSHOT` | healthchecks.io ping URL for `snapshot` |
| `HC_PING_URL_UNDERSTAT` | ping URL for `understat` |
| `HC_PING_URL_API_FOOTBALL` | ping URL for `api_football` |
| `HC_PING_URL_FOOTBALL_DATA` | ping URL for `football_data` |
| `HC_PING_URL_THE_ODDS_API` | ping URL for `the_odds_api` |
| `HC_PING_URL_TOUCHLINE` | ping URL for `touchline` (predicted-XI raw capture) |
| `HC_PING_URL_OPS_TICK` | ping URL for `ops-tick` |
| `HC_PING_URL_OPS_CATCHUP` | ping URL for `ops-catchup` |
| `HC_PING_URL_SECRET_ROTATION` | ping URL for `secret-rotation-reminder` |
| `HC_PING_URL_AUTH_CHECK` | ping URL for `auth-check` (ops-01 daily token monitor) |
| `HC_PING_URL_CI` | ping URL for nightly full CI (`ci.yml` schedule / dispatch) |
| `ANTHROPIC_API_KEY` | optional: enables the `experiment-proposer` agent; absent = clean skip (see Experiment proposer agent) |

### healthchecks.io check table (configure later)

| Check name | Workflow | Period | Grace | Cron (UTC) |
|---|---|---|---|---|
| `fplt-snapshot` | `snapshot.yml` | 15 min | 45 min | `*/15 * * * *` |
| `fplt-understat` | `understat.yml` | 3 days | 1 day | `30 22 * * 0,1,6` |
| `fplt-api-football` | `api_football.yml` | 6 h | 3 h | `15 */6 * * *` |
| `fplt-touchline` | `touchline.yml` | 3 h | 3 h | `40 */3 * * *` |
| `fplt-football-data` | `football_data.yml` | 15 min | 45 min | `12,27,42,57 * * * *` (fixtures.csv when due) + `0 6 1 * *` (E0) |
| `fplt-the-odds-api` | `the_odds_api.yml` | 15 min | 45 min | `5,20,35,50 * * * *` (captures when due: 6 h + deadline checkpoints) |
| `fplt-ops-tick` | `ops-tick.yml` | 15 min | 45 min | `7,22,37,52 * * * *` |
| `fplt-secret-rotation` | `secret-rotation-reminder.yml` | 2 days | 1 day | `0 9 * * *` |
| `fplt-auth-check` | `auth-check.yml` | 1 day | 12 h | `17 8 * * *` |
| `fplt-ci` | `ci.yml` (nightly full matrix) | 1 day | 12 h | `17 5 * * *` |
| `fplt-ops-catchup` | `ops-catchup.yml` | n/a (dispatch) | — | manual |

Wire each check's "when down" integration to the same ntfy topic as `NTFY_URL`.
Paste each check's ping URL into the matching `HC_PING_URL_*` secret.

### Forced-failure smoke test

After `NTFY_URL` is set:

```bash
gh workflow run snapshot.yml -f simulate_failure=true
```

Expect exactly one ntfy alert with the Actions run URL. Heartbeat must not ping.

### 60-day scheduled-workflow disable (choice: runbook, not keepalive)

GitHub disables scheduled workflows on public repos after ~60 days without
repository activity. A monthly "re-enable" keepalive does not create that
activity and can itself be disabled, so **ops-03 relies on heartbeats** to
notice silence and documents the fix here (no keepalive workflow; also
[ops-03: Heartbeat missing](#ops-03-heartbeat-missing)):

1. healthchecks.io (or ntfy from a missed ping) alerts that a check is down.
2. Open the workflow in the Actions tab → **Enable workflow**, or
   `gh workflow enable <name>.yml`.
3. Optionally push a trivial docs commit so the 60-day inactivity clock resets.
4. Confirm the next scheduled run pings the heartbeat (or re-run via
   `workflow_dispatch`).

## Dependency updates (ops-12 / Renovate)

Weekly Renovate (`renovate.json`) groups updates and never auto-bumps
`fplt-mc` (that pin follows `mc-release` only):

| Group | Scope | Automerge | Labels |
|---|---|---|---|
| `dev tools (patch/minor)` | `dependency-groups.dev` patch/minor | yes, on green CI | `deps:dev` |
| `dev tools (major)` | dev majors | no | `deps:dev` |
| `runtime libraries` | `project.dependencies` | **no** | `deps:runtime`, `equivalence` |

Runtime PRs trigger `.github/workflows/deps-equivalence.yml`, which runs
`fplt deps-equivalence` against the fixed board
`configs/evals/runtime_deps_equivalence.yaml` (`kind: environment`, §7.4).
Merge requires CI green **and** this check; Renovate must not automerge
runtime PRs. Enable full promote-eval execute with repo variable
`DEPS_EQUIVALENCE_LIVE=true` (and R2 / snapshots access as for ops-tick).
Until then the workflow prepares the EvalSpec and soft-skips execute.

**Prod freeze hook (ops-04):** `fplt deps-equivalence --check-freeze-only`
calls `fplt.ops.freeze.in_prod_freeze` (wraps staged freeze windows) and
fails the job while a deadline freeze is active. Wire the same hook into
Renovate automerge / branch protection so bot PRs never merge inside the
freeze window.

**Owner setup:** install the Renovate GitHub App on `e-mcm/fplt`, create
labels `deps:dev`, `deps:runtime`, and `equivalence` if missing, set
`DEPS_EQUIVALENCE_LIVE=true` when staged data is available on runners, and
require the `deps-equivalence` check on runtime PRs.

## Workflow timeouts (ops-11)

Every job under `.github/workflows/` sets `timeout-minutes` (no reliance on
GitHub's 6 h default). Sized at roughly 2–3× expected p95 wall time:

| Workflow / job | `timeout-minutes` | Rationale |
|---|---|---|
| `ops-tick` / `tick` | 90 | > 5× production HiGHS `time_limit_s` (600s) for chip-board solves |
| `ops-catchup` / `catchup` | 180 | Multi-GW catch-up; > 15× one solver budget |
| Capture `capture` jobs | 20–30 (vaastav 90) | Snapshot / fetch + R2 upload; vaastav full mirror needs headroom (#353) |
| Capture / ops `alerts` | 5 | Heartbeat + ntfy only |
| `ci` lint / tests / builds | 5–90 | Lint 20; production-governance 10; linux test 60; macOS mc build 90 |
| `mc-release` | 15–90 | Same order as CI mc builds |
| `deps-equivalence` | 180 | Runtime equivalence board (ops-12) |
| `secret-rotation-reminder` / `remind` | 10 | Issue create only |
| `secret-rotation-reminder` / `alerts` | 5 | Heartbeat + ntfy |

CI lints: `uv run python scripts/check_workflow_timeouts.py`,
`scripts/check_workflow_r2_environment.py`, and
`scripts/check_workflow_concurrency.py` (also in `make check`). A missing or
non-positive `timeout-minutes` fails the job; concurrency lint fails if
`ci.yml` cancels main runs or a scheduled workflow lacks a concurrency group
(#305).

## Secret inventory (ops-11)

Where each secret lives, who it is scoped to, and when to rotate. Calendar
dates live in `configs/ops/secret_rotation.yaml`; the
`secret-rotation-reminder` workflow opens a GitHub issue a week before each
`next_due`. Never log secret values.

### GitHub Actions (repo → Settings → Secrets and variables → Actions)

| Name | Kind | Scope / used by | Rotation |
|---|---|---|---|
| `R2_ACCOUNT_ID` | secret | Capture + ops (Cloudflare account id) | Yearly with R2 tokens |
| `R2_ACCESS_KEY_ID` | secret | Same; `fplt-gha-writer` Access Key ID | Yearly |
| `R2_SECRET_ACCESS_KEY` | secret | Same; `fplt-gha-writer` secret | Yearly |
| `API_FOOTBALL_KEY` | secret | `api_football.yml` (aliases below also accepted) | On API-Sports plan change / yearly review |
| `APISPORTS_KEY` | secret | Alias for API-Football key | Same |
| `FPLT_API_FOOTBALL_KEY` | secret | Alias matching local Settings name | Same |
| `THE_ODDS_API_KEY` | secret | `the_odds_api.yml` (free plan, 500 credits/month) | On plan change / yearly review |
| `FPLT_ENTRY_ID` | secret | `ops-tick` / `ops-catchup` live squad | When entry changes |
| `FPLT_FPL_API_TOKEN` | secret | Live my-team JWT (~8 h expiry) | Continuous (ops-01 / `fplt auth`); not on the yearly calendar |
| `FPLT_NTFY_URL` | secret | Recommendation push from ops tick | Yearly / if leaked |
| `NTFY_URL` | secret | Failure alerts from capture + ops `alerts` jobs | Yearly / if leaked |
| `HC_PING_URL_SNAPSHOT` | secret | healthchecks.io ping for `snapshot` | Yearly / if leaked |
| `HC_PING_URL_UNDERSTAT` | secret | Ping for `understat` | Yearly / if leaked |
| `HC_PING_URL_API_FOOTBALL` | secret | Ping for `api_football` | Yearly / if leaked |
| `HC_PING_URL_FOOTBALL_DATA` | secret | Ping for `football_data` | Yearly / if leaked |
| `HC_PING_URL_OPS_TICK` | secret | Ping for `ops-tick` | Yearly / if leaked |
| `HC_PING_URL_OPS_CATCHUP` | secret | Ping for `ops-catchup` | Yearly / if leaked |
| `HC_PING_URL_SECRET_ROTATION` | secret | Ping for `secret-rotation-reminder` | Yearly / if leaked |
| `HC_PING_URL_CI` | secret | Ping for nightly full CI (`ci.yml`) | Yearly / if leaked |
| `GITHUB_TOKEN` | auto | Default Actions token (`mc-release` Pages publish; reminder issues) | GitHub-managed |

### GitHub Actions variables (not secrets)

| Name | Purpose |
|---|---|
| `DATA_BUCKET` | R2 data bucket name (`fplt-data`) |
| `LAB_BUCKET` | R2 lab bucket name (`fplt-lab`) |
| `OPS_PAUSE` | `true` emergency-stops GHA ops ticks (overrides `live:`) |
| `FPLT_PRODUCTION_MODELS` | Optional live model override |
| `FPLT_PLAN_HORIZON` | Optional plan horizon override |
| `DEPS_EQUIVALENCE_LIVE` | `true` enables ops-12 equivalence execute on runners |

### Local (`~/.config/fplt/env`)

| Name | Scope | Rotation |
|---|---|---|
| `FPLT_ENTRY_ID` / `FPLT_FPL_API_TOKEN` | Owner Mac / VPS; mode `600` | Token ~8 h (prefer `fplt auth from-browser` / `fplt auth set`) |
| `FPLT_API_FOOTBALL_KEY` | Local injuries fetch | On plan change |
| `FPLT_R2_ACCOUNT_ID` / `FPLT_R2_ACCESS_KEY_ID` / `FPLT_R2_SECRET_ACCESS_KEY` | Owner token (`fplt-owner`) for both buckets | Yearly with R2 tokens |
| `FPLT_DATA_BUCKET` / `FPLT_LAB_BUCKET` | Bucket names | Rarely |
| `FPLT_NTFY_URL` / `FPLT_SMTP_*` | Alerts | Yearly / if leaked |

### Modal / cloud agents

| Name | Scope | Rotation |
|---|---|---|
| Modal Secret with `fplt-agent` R2 keys | Object Read on `fplt-data`; Read & Write on `fplt-lab` | Yearly with R2 tokens |
| Cloud-agent env (same agent token) | Same permissions; never write to `fplt-data` | Yearly |

Token layout: `docs/archive/proposals/r2-data-bucket-plan.md` §2.3. After rotating R2,
bump `next_due` for `r2-tokens` (and usually `ntfy-and-heartbeats`) in
`configs/ops/secret_rotation.yaml`.

## Spend caps — owner steps (ops-11)

**Agents do not set these.** The owner should configure billing limits in each
provider UI so a runaway job cannot silently rack up cost:

1. **Modal workspace budget**
   - Open the Modal dashboard → Settings / Billing (workspace).
   - Set a workspace spending limit or budget alert at a level you are
     willing to lose on a bad week of experiment runs.
   - Confirm the workspace used by `fplt exp` / lab arms is the one capped.

2. **Cloudflare R2 billing notifications**
   - Cloudflare dashboard → Billing → Notifications (or R2 analytics).
   - Add an alert when R2 storage or Class A/B operations approach the free
     tier (or your paid plan threshold).
   - Buckets: `fplt-data` (immutable raw/curated) and `fplt-lab` (runs /
     experiments). No lifecycle deletes on locked prefixes — growth is
     expected; the alert is the safety net.

Record the chosen limits somewhere outside git if needed; this runbook only
documents *that* they must be set, not the dollar amounts.


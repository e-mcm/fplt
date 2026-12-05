# The weekly experiment loop

**Status:** proposal (2026-11-29). **Tracker:** #455 (issues #441–#454).
**Builds on:**
- `weekly-lines-and-post-gw.md`: post-GW analysis, `forecast_scores`, misses, shadow lines;
- `model-improvement-toolkit.md`: error attribution, signal screen, patch engine, component experiments, decision engine, two-stage screening, sweeps;
- `fplt-experiments.md`: experiment definition and storage.

## 0. The loop

```
GW final (data_checked)
  → 1. post-GW analysis          (built: #393–#397, #401, #402)
  → 2. weekly brief              ranked gaps with evidence (code, deterministic)
  → 3. proposal                  agent turns gaps into ≤3 experiment specs (PR)
  → 4. kick-off                  manual (UI button / owner command) or auto (opt-in)
  → 5. run                       GHA experiment runner → fplt-lab
  → 6. results                   verdict + summary, idea register updated, ntfy
  → 7. view                      UI experiments page
  → 8. (optional) approve        winner becomes the challenger shadow line
```

Design rules:
- **Evidence in, evidence out.** Proposals must cite gaps from the brief. Results are stored as the same measure tables every other stage uses.
- **Agents propose config, not code.** A proposal is a set of `PipelineSpec` patches (parameters, component swaps, sweeps). An idea that needs new code becomes a normal issue and PR first, and is proposed as an experiment once merged.
- **The owner decides what runs** (unless auto-run is enabled, §4.2), and **always decides what ships.**
- **Agent-agnostic.** The hand-off is a GitHub issue plus a prompt stored in the repo, so Claude, Codex or Cursor agents can all do the proposal step.

## 1. Cadence (typical GW)

| When | What |
|---|---|
| `data_checked` flips (usually 1–2 days after the last match) | ops-tick `post_gw` writes the analysis run (§2 of the post-GW spec), then the **brief** |
| Same tick | Workflow opens the GW's **proposal issue** with the brief |
| Within ~24 h | Agent opens a **proposal PR** (≤3 specs) linked to the issue |
| Owner reviews | Merges or edits the PR; clicks **Run** (or comments `/run-experiment <id>`) |
| Overnight | Runner executes the batch (screen → decide) |
| Next morning | ntfy summary; results on the UI experiments page |
| Before the next deadline | Owner optionally approves a winner as challenger (§8) |

## 2. Weekly brief (code, deterministic)

`fplt loop brief --season S --gw N` reads the GW's post-GW analysis run, plus season-to-date aggregates, and writes `brief.json` (pandera / pydantic schema) and `brief.md` into the same analysis run. Each item in the ranked list is a **gap**:

| Field | Example |
|---|---|
| `gap_id` | `minutes.calibration.def.price_lt_5` |
| `kind` | `component_share` · `calibration` · `signal` · `predictable_misses` · `line_gap` · `selection_bias` |
| `component` | `minutes` / `scoreline` / `involvement` / `other` / `planner` |
| `evidence` | statistic, CI, n, q-value, link to the table rows |
| `season_to_date` | true (the brief ranks on season to date; the week is context only) |
| `prior_attempts` | idea-register entries touching the same `gap_id` |

Ranking: by expected value of fixing it, approximately (component oracle-gain share) × (size of the miscalibration or signal effect), with ties broken by CI width. Thresholds and the cap (default the top 8) live in `configs/loop.yaml`.

Sources, all already built:
- component **oracle-gain shares** (#401);
- **signal screen** hits with q < 0.1 (#402);
- **calibration** failures: PIT, coverage, reliability, Mincer–Zarnowitz slices whose CI excludes the target (#395);
- clusters of **predictable-at-T−90m misses** (#394);
- **line gaps** (#392);
- **selection-conditional bias** (#395).

## 3. Proposal (agent)

- **Trigger:** after the brief is written, `experiment-proposals.yml` (GITHUB_TOKEN `issues: write`) opens one issue per GW, "GW13 experiment proposals", labelled `experiment-proposal`, with `brief.md` as the body and a link to `brief.json` in R2.
- **Prompt in repo:** `docs/agents/experiment-proposer.md`. The agent must:
  - read the brief, the idea register and the relevant specs;
  - propose at most `loop.max_proposals` (default 3) experiments;
  - write each as a spec file `configs/experiments/proposals/<season>-gw<N>-<slug>.yaml` with `hypothesis`, `gap_ids` (must exist in the brief), `intervention` (a patch: path, component swap or sweep grid), `measures` (the stage(s) consistent with the intervention point), `expected_effect` (direction plus rough size), `gates`, and `est_cost_minutes`;
  - append an entry to the idea register;
  - open **one PR** referencing the issue.
- **Idea register:** `configs/experiments/register.yaml`, git-tracked, one entry per idea: `idea_id`, `hypothesis`, `gap_ids`, `spec`, `status` (`proposed` → `queued` → `running` → `keep` / `revert` / `inconclusive` / `inert` / `rejected`; `inert` = the B1 abort found arms that cannot differ), `experiment_id`, `decided_at`, `reason`. `fplt loop ideas check <spec>` fails when an equivalent patch (same resolved `pipeline_hash` vs the same base) already ran, unless the spec sets `rerun_reason`.
- **Validation in CI:** `fplt exp validate <spec>` runs on every proposal PR (a CI job filtered on `configs/experiments/**`) and checks:
  - the patch resolves, and the diff equals the patch;
  - the measure stage is at or after the intervention point;
  - every `gap_id` exists in that GW's brief;
  - the gates are present;
  - the holdout season isn't in the screening window;
  - the cost is within budget;
  - it isn't a duplicate;
  - no arm resolves to the base pipeline (`inert`, model review B1);
  - the expected effect is detectable on the primary window when earlier runs exist (`power`, B5);
  - the GW has at most `max_proposals` proposals (B4).

## 4. Kick-off

### 4.1 Manual (default)
Either of:
- **UI:** a **Run** button on a proposal (local Streamlit). It calls `gh workflow run experiment.yml -f spec=<path> -f ref=main` via the owner's `gh` login.
- **GitHub:** an owner comment `/run-experiment <slug|all>` on the proposal issue or PR. `experiment-command.yml` accepts it only when `github.event.comment.author_association` is `OWNER` (or the actor has admin permission), then dispatches the runner. **Built (loop #448):** `.github/workflows/experiment-command.yml` on `issue_comment`; `fplt loop run-command` (`fplt.loop.run_command`) parses the command, checks owner/admin, resolves `<slug|all>` to proposal paths on `main`, and prints `dispatch=` lines; the workflow runs `gh workflow run experiment.yml -f spec=… -f ref=main` and replies with the run URL(s). Untrusted inputs pass via env only.

A spec is runnable only once it's on `main` (the proposal PR is merged), so every run is traceable to reviewed config.

### 4.2 Auto-run (opt-in, off by default)
With `configs/loop.yaml` `auto_run: true`, merged proposals that are **config-only**, validate cleanly and fit the **weekly budget** (`budget_gha_minutes_per_week`, default 360) are dispatched automatically after merge. Everything else waits for a manual run. The budget is checked against `status/experiments/budget.json` (the sum of recorded runtimes in the current ISO week). **Built (model review B4):** `.github/workflows/experiment-autorun.yml` runs on pushes to `main` that touch `configs/experiments/proposals/**`. It lists the proposals the push added, asks `fplt loop auto-run` (`fplt.loop.auto_run.plan_auto_runs`) which to dispatch, and runs `gh workflow run experiment.yml -f spec=<path> -f ref=<merge sha>` for each `dispatch=` line. `plan_auto_runs` dispatches nothing while `auto_run` is false, re-validates each proposal (brief rule off, as in CI), and spends `est_cost_minutes` in sorted order against the week's remaining budget, read-only from `fplt-lab`. Runs dispatched but not yet published are not in the ledger yet, so a batch can overrun by the runs in flight; `concurrency: experiments` still runs them one at a time.

## 5. Runner

`experiment.yml` (`workflow_dispatch`: `spec`, `ref`; concurrency group `experiments`, `cancel-in-progress: false`; timeout 360; `environment: r2`):
1. Check out `ref` and install the locked deps (with the `fplt-mc` wheel, never built).
2. Pull the latest curated build from `fplt-data` (read-only: `fplt data pull --build latest`).
3. Run `fplt exp run <spec>`. It submits the experiment (freezes the gates, assigns arms with catalog reuse), then executes:
   - **stage 1 screen:** component and forecast measures via the component cache (`fplt exp component` machinery, reduced `n_sims` allowed);
   - **stage 2 decide:** survivors only, decisions suite / `simulated_season` (two-stage screening #408, decision engine #407, sweeps #409);
   - the holdout re-test for the selected arm only.
4. Write the experiment manifest, measure tables, `verdict.json` and `summary.md` to **`fplt-lab`** `experiments/exp=<id>/`, and the runs to `fplt-lab/runs/`.
5. Update the idea register status via a bot PR (or a `status/experiments/register_updates.jsonl` that the next proposal PR folds in, if bot PRs aren't wanted), update the budget ledger, and send ntfy: "exp minutes-blend: KEEP (+0.8 RPS skill, CI [0.3, 1.2]); stage 2 squad points +4.1 [−2, 10]".
   *Built (B4 step 4):* `fplt exp publish` appends the jsonl rows, and the daily `experiment-register-sync.yml` runs `fplt loop ideas sync --pull` and opens the register bot PR for a human to merge. A spec with no register entry (an EvalSpec, say) is seeded from the spec instead of being skipped.

`summary.md` is generated from the results (template: hypothesis → evidence → arms → stage results → verdict → caveats). A later option is an agent-written commentary appended below it, clearly marked.

## 6. Results data on the laptop

`fplt data pull --experiments [--since 14d]` (owner token, reads `fplt-lab`) pulls the experiment manifests, measure tables, verdicts and summaries, plus the GW briefs from `fplt-data`. The UI reads only local data.

## 7. UI: Experiments page

- **Proposals:** per GW, the brief's top gaps, each linked to the proposals targeting it; spec summary, validation status, estimated cost, and a **Run** button (§4.1).
- **Queue / running:** dispatched and in-progress runs (from workflow status via `gh run list`, plus manifests).
- **Results list:** experiment, hypothesis, gap, verdict badge, headline effect ± CI, the stage it stopped at, cost, date. Filterable by component, verdict and GW.
- **Detail:** hypothesis and evidence (gap rows from the brief), arms (resolved diff), stage-1 table (component and forecast metrics per arm, with BH q-values), stage-2 table (paired per-GW differences, cumulative CI plot), holdout result, verdict and reason, `summary.md`, timings.
- **Register view:** every idea with its status history, so nothing is tried twice without a reason.

All panels use the existing renderer registry and measure-table shapes. There's no per-experiment custom code.

## 8. Approve → challenger (optional, last)

On a `keep` verdict, an **Approve as challenger** button opens a PR that sets the challenger shadow line (#391's slot) in `configs/ops/production.yaml` to the winning `PipelineSpec`, citing the experiment id. CI's governance check verifies the verdict. Promotion to **primary** stays a separate owner PR after N live weeks (`loop.promotion_min_weeks`, default 6) of non-negative paired difference vs the primary, with chips and ex-chips (#392).

*Built (B4 step 5), narrower than above:* the automatic PR only mints the kept patched arm (`fplt spec mint`: the ModelSpec file plus one lock line). It does not edit `configs/ops/production.yaml`, because promotion stays human-approved; the PR body carries the challenger line and the `promote-eval-run:` marker for the human to add.

## 9. Guardrails

- **Multiple testing:** BH across arms within an experiment (stage 1), and the register counts attempts per `gap_id`. The brief shows the count, so repeated fishing on one gap is visible.
- **Holdout discipline:** the holdout season is touched only by the selected arm's re-test, and each touch is logged with a per-season counter in the register. The UI warns past `loop.max_holdout_touches` (default 10) per season.
- **Budget and concurrency:** one experiment at a time (concurrency group), and a weekly GHA-minutes budget.
- **No prod writes:** the runner never writes `fplt-data` (except reading builds) and never edits `configs/ops/`. Approval goes through a PR (§8).
- **Data scope:** experiments read only curated builds (PIT via `PITView.from_build`), never raw.

## 10. PR sequence (each under ~200 lines of non-test code)

1. `configs/loop.yaml` + brief schema + `fplt loop brief` (ranked gaps from existing post-GW tables); the post-GW step writes the brief.
2. `experiment-proposals.yml`: open the GW proposal issue from `brief.md`.
3. Proposer prompt `docs/agents/experiment-proposer.md`, the spec template, `configs/experiments/register.yaml` and `fplt loop ideas` (list / check duplicate).
4. `fplt exp validate` + the CI job for `configs/experiments/**`.
5. `fplt exp run`: submit + execute stage 1 (component / forecast) and write results.
6. `fplt exp run` stage 2 + holdout + `verdict.json` + `summary.md` (decision engine, two-stage, sweeps).
7. `experiment.yml` runner (pull build, run, push to lab, ntfy, budget ledger, register update).
8. `experiment-command.yml`: owner-only `/run-experiment` comments → dispatch. **Built (#448).**
9. `fplt data pull --experiments` (lab → laptop) + `--build latest` if missing.
10. UI experiments: results list + detail.
11. UI proposals + queue panels + **Run** button.
12. Auto-run mode (`auto_run`, config-only check, budget), default off.
13. (Optional) Approve-as-challenger PR button + promotion-weeks check.
14. **End-to-end dry run** on real data: a minutes-blend sweep proposed from a real brief, run on GHA, viewed in the UI. Record timings in the spec.

Tests throughout:
- brief ranking on synthetic post-GW tables;
- the proposal validator rejects bad stage/measure pairs, unknown gaps, holdout overlap and duplicates;
- the comment trigger ignores non-owners;
- auto-run respects the budget and config-only;
- the runner writes only to lab (asserted with a local-dir remote);
- register status transitions;
- UI AppTest smoke for each panel.

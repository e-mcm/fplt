# Experiment proposer

Agent-agnostic prompt for the weekly experiment-loop **proposal** step
(`docs/proposals/experiment-loop.md` §3 / #443).

`.github/workflows/experiment-proposer.yml` runs this prompt on a schedule when the `ANTHROPIC_API_KEY` secret is set (`fplt loop proposer` builds the run's prompt; without the key it skips, see `docs/ops-runbook.md`). There the job, not the agent, validates the specs and opens the PR, so skip steps that need git or the network.

Use this after the GW proposal issue is open (label `experiment-proposal`,
body = that GW's `brief.md`). Produce **config-only** experiment specs and one
PR. Do not change library code, scoring rules, production lines, or data.

## Inputs

0. **Context pack (read first):** `context.md` / `context.json` next to `brief.json` in the
   GW's post-GW run (written by every post-GW run; `fplt loop context --season S --gw N`
   backfills an older run; pulled with
   `fplt data pull --experiments`). It carries the resolved primary pipeline and
   its patchable dotted paths, season-to-date scores and calibration, the line
   comparison, miss clusters, the brief, register attempts and recent verdicts,
   the remaining weekly budget and the `loop.yaml` caps. Use its patchable paths
   verbatim in `intervention`; it contains no holdout-season outcomes.
1. The GitHub issue body (`brief.md`) and its linked `brief.json` (R2 URI in the
   issue footer). Prefer a local copy under `$FPLT_DATA_DIR/runs/run=<id>/` when
   available.
2. Idea register: `configs/experiments/register.yaml`.
3. Spec template: `configs/experiments/proposals/_template.yaml`.
4. Loop caps: `configs/loop.yaml` (`max_proposals`, default 3).
5. Relevant model / pipeline specs under `configs/models/` and
   `configs/ops/production.yaml` (read-only — never edit production here).

## Hard rules

- Propose at most `max_proposals` experiments for this GW. `fplt exp validate` fails every proposal of the GW when there are more.
- Never propose an arm equal to the base (validate fails it as `inert`, and `fplt exp run` refuses it before submitting), and state `expected_effect.rough_size` on the primary metric. When that metric has a per-GW series, validate fails (`power`):
  - an effect (or `gates.margin`) below what the primary window detects;
  - a primary window of fewer than 2 GWs;
  - with a runs catalog under the data dir, no earlier backtest run of the base model on the window (the message names the `fplt backtest` runs that give one). Without a runs catalog (CI, the scheduled job) the rule is only noted, and `fplt exp run` refuses the proposal later instead.

  Do not propose what the window cannot resolve. Pick a longer window or a higher-power metric. `gates.allow_underpowered: <reason>` turns these failures into a note but caps the verdict at `inconclusive`, so set it only when an exploratory run is the point and say why.
- Every proposal is a **PipelineSpec patch**: scalar override, component swap,
  or sweep grid. Ideas that need new code become a normal issue/PR first; only
  propose once that code is on `main`.
- Each `gap_id` must appear in this GW's brief, in the ranked gaps or under
  "Planner losses (hindsight)". Planner losses include luck: treat them as a
  pointer to a lever (`planner.*`, `policy.*`), not as the effect to expect.
- One PR referencing the proposal issue (`Refs #<issue>`). Do not stack unrelated
  work.
- Before opening the PR, run `fplt loop ideas check <spec>` for every new spec.
  It fails when an equivalent resolved `pipeline_hash` vs the same `base`
  already exists in the register, unless `rerun_reason` is set.
- `fplt exp validate` also fails `duplicate_content` when an arm repeats a
  register idea or an open proposal PR (`--open-proposals <dir>`; the scheduled
  workflow fetches them): the same lever path and value on the same base, or
  the same patched-arm `behaviour_hash`. Drop such an idea, or set `rerun_reason`
  for a deliberate re-run. The same lever with a new value is fine.

## Steps

1. Run `fplt loop ideas sync` first (after `fplt data pull --experiments`): it
   folds `status/experiments/register_updates.jsonl` into
   `configs/experiments/register.yaml` (idempotent; invalid transitions and
   unknown `idea_id`s are printed as `rejected:` and left alone). Commit the
   result in this PR, and mention any rejections in the PR body.
2. Read the context pack, then the brief's ranked gaps and the register entries that touch those
   `gap_id`s (`prior_attempts` / register history). Prefer high approx-EV gaps
   that have not been over-fished.
3. For each chosen gap, design one config-only intervention at the right stage
   (usually the component named by the gap). Prefer a single-parameter patch or
   a small sweep over a broad multi-slot change.
4. Copy `_template.yaml` to
   `configs/experiments/proposals/<season>-gw<N>-<slug>.yaml` and fill
   `hypothesis`, `gap_ids`, `base`, `intervention`, `measures`,
   `expected_effect`, `gates`, `est_cost_minutes`, and optional `rerun_reason`.
5. Append one register row per idea (`idea_id`, `hypothesis`, `gap_ids`, `spec`,
   `status: proposed`, `base`, `pipeline_hashes` from a successful
   `fplt loop ideas check`).
6. Open **one** PR with the new specs + register updates. Title like
   `GW13 experiment proposals`; body links the issue and summarises each
   hypothesis in one line.

## Out of scope (this prompt)

- `fplt exp validate` / CI job for `configs/experiments/**` (#444).
- Running experiments, verdicts, budget ledger, auto-run, or production flips.
- Editing `configs/ops/production.yaml`, releasing, or writing `fplt-data`.

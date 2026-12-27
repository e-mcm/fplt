# configs/

YAML that drives models, scoring, chips, evals, and live ops. **No hyperparameters in source** — change behaviour here (or via env overrides documented below).

| Path | Purpose | Entrypoint / loader |
|---|---|---|
| `models/*.yaml` | `ModelSpec` per registered kind | `fplt.models.spec` / `@register_model` |
| `models/registry.lock.yaml` | `name → spec_hash` pin (B8; hash scheme v2 reproduces every v1 entry, and a new default-off param does not drift it) | `fplt.models.spec_identity.check_registry_lock` |
| `models/model_id_aliases.yaml` | Append-only `old → new` `model_id` / `spec_hash` rows for specs that moved when they gained `data_sources` (F1, design §5.2) | `fplt.models.spec_identity.check_model_id_aliases` / `canonical_model_id` |
| `scoring/<season>.yaml` | FPL points rules for that season | `fplt.scoring.Rules.for_season` |
| `chips/<season>.yaml` | Chip grants / windows | `fplt.scoring.chips` |
| `ops/production.yaml` | Live unattended models + plan horizon + `pipeline:` (B11 PipelineSpec) | `fplt.automation.production.load_production_ops` / `load_production_pipeline` |
| `ops/data_gates.yaml` | Capture sanity-gate thresholds (ops-06 / A10) | `fplt.data.gates.load_data_gates_config` |
| `ops/data_audit.yaml` | Curated-store audit thresholds: copies per key, capture rate, `available_at` (#609) | `fplt.data.audit.load_data_audit_config` |
| `ops/drift_monitor.yaml` | Live vs backtest drift thresholds (ops-09; alert only) | `fplt.automation.drift.load_drift_monitor_config` |
| `ops/model_health.yaml` | Model-health board: challengers, run-kind preference, calibration deciles, paired-gap alert `k` / `m` (B7; alert only) | `fplt.automation.model_health.load_model_health_config` |
| `optimise/chip_hold_gate.yaml` | Opt-in chip-scheduler points hold gate: per chip × window gain quantiles, per-GW `p_landmark`, `margin`, `centre` (`calibrated` default / `squad`: shift the quantiles to the squad's forecast median), provenance (fitted on 2024-25 + 2025-26 under 2025/26 chip rules with `fplt calibrate-chip-gate`, so it covers the first / second windows only; heuristic stays default) | `fplt.optimise.chip_gate.load_chip_hold_gate` / `write_chip_hold_gate`; `fplt.optimise.chip_calibration`; `fplt.optimise.chip_terminal` (the opt-in `valued` arm's MILP chip terminal values) |
| `optimise/chip_hold_gate_squad.yaml` | The same fitted hold gate with `centre: squad` (quantiles shifted to the squad's forecast median each deadline). Named by `pipeline.policy.chips.hold_gate` or `fplt plan --chip-arm gated --chip-hold-gate`; a test keeps it equal to `chip_hold_gate.yaml` apart from `centre`. | `fplt.optimise.chip_gate.load_chip_hold_gate` / `chip_hold_gate_config_path` |
| `optimise/draft_noise.yaml` | Opt-in seeded noisy GW1 draft for decision replays (`--draft-seed`): `scale` = sd of the log of each player's multiplicative forecast factor (default 0.3; derivation in the file) | `fplt.optimise.draft_noise.load_draft_noise_config` |
| `output_sanity.yaml` | Hard bounds on realised-points outputs (player–GW actuals, team GW totals) | `fplt.optimise.sanity.OutputBounds.load` |
| `loop.yaml` | Weekly experiment-loop caps (brief top-N, max proposals, budget, auto_run, promotion / holdout) and inert-lever abort defaults (`inert_*`) | `fplt.loop.config.load_loop_config` / `fplt loop brief` |
| `experiments/register.yaml` | The one experiment register (B2c, schema v2): idea rows (status machine + pipeline_hashes for duplicate checks) and written promote calls (`written`: verdict ↔ EvalSpec ↔ audit ↔ hashes) | `fplt.backtest.experiment_register`; views `fplt.loop.ideas` / `fplt loop ideas list\|check` (#443) and `fplt.backtest.results_registry` |
| `experiments/proposals/` | Config-only proposal specs (`_template.yaml` + per-GW YAMLs) | proposer prompt `docs/agents/experiment-proposer.md` |
| `boards/reference.yaml` | Frozen live-comparable board flags + deterministic HiGHS | `fplt.optimise.reference_board.load_reference_board` |
| `evals/*.yaml` | Promote-eval / bakeoff specs | `fplt promote-eval` / `fplt bakeoff` |
| `evals/results/<id>/…/audit.json` | Committed promote-eval audits for written calls on the register | `fplt.backtest.results_registry` |
| `squad_state.yaml` | Local squad / banking / bench knobs | Optimiser / `fplt plan` |
| `understat/`, `api_football/`, `football_data/`, `the_odds_api/` | External id / name maps | See each subdir README (`the_odds_api/`: header of `team_names.yaml`) |

## Invariants

- New model → add YAML under `models/` and register the kind; do not hardcode params in Python.
- New season → add `scoring/<season>.yaml` (and chip rules when needed) before backtesting that season.
- Live list stays **short**: edit `ops/production.yaml` or set `FPLT_PRODUCTION_MODELS` / `FPLT_PLAN_HORIZON` (env wins). Never silently multi-arm live.
- **Never edit a production ModelSpec in place** — bump the versioned YAML name and retarget `ops/production.yaml`. CI `governance-check` requires a PR body line `promote-eval-run: <run_id>` with a `keep` verdict (ops-09).
- CLI / `make plan` still use `DEFAULT_PLAN_HORIZON` in `fplt.optimise.plan`; ops YAML feeds catch-up / pre-deadline only.
- Map files are reviewed in git; unmapped external ids stage with null `player_key` / `team_key`.

## Agents

- Architecture: [`docs/design.md`](../docs/design.md) §5 (models), §6 (scoring), §7–8 (eval / ops).
- Eval workflow: [`docs/feature-eval-pipeline.md`](../docs/feature-eval-pipeline.md).
- External map maintenance: READMEs in `understat/`, `api_football/`, `football_data/`.

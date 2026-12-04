# Promote results: committed audits

Written promote calls live on the one experiment register,
`configs/experiments/register.yaml` (model review B2c). Each call sits under a
record's `written:` block: verdict, EvalSpec (or decision-policy lever),
windows, audit paths and data hashes. The register is not a second production
list. This folder keeps the audits those windows point to (paths are relative
to `configs/evals`).

| File | Role |
|---|---|
| `<id>/<role>/audit.json` | Reproducibility record copied from the promote run |

Load the calls with `fplt.backtest.results_registry.load_results_registry()`.
Mark provisional keeps with `written.provisional: true` and
`written.provisional_reason`. The record's `experiment_id` links a human
keep/drop/tune call to the write-once `experiments/exp=<id>/` evidence folder
(Stage C); leave it out on legacy entries. The v1 file
`configs/evals/results/registry.yaml` was migrated by
`scripts/migrate_registers.py`; git history keeps it.

After changing a call, regenerate `docs/results.md` with
`uv run python scripts/render_results.py` (a drift test checks it).

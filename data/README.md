# data/

Default `$FPLT_DATA_DIR` (gitignored contents). Layout and table names are defined in [`docs/design.md`](../docs/design.md) §4.3 — do not invent a parallel schema here.

Tracked in git under this directory:

- `README.md` — this file
- `.gitkeep` — keeps the empty tree in version control

Everything else (`raw/`, `curated/`, `staged/`, …) is local/R2 data and is gitignored.

## Invariants

- **`raw/` is write-once.** Never modify or delete raw captures in library code.
- **`curated/` is write-once** (content-addressed tables + build manifests). Never overwrite a `sha=` parquet or `build=*.json`.
- Derived trees (`staged/`, `features/`, `artifacts/`, `predictions/`, `plans/`, ledger, …) are rebuildable; curated builds are the durable snapshot of staged.
- Paths come from `fplt.settings` — never hardcode `./data` in new code.

Bootstrap historical seasons: `make bootstrap-vaastav` (via `scripts/bootstrap_vaastav.py` / `vaastav.yml` and R2). Capture cadence: [`docs/design.md`](../docs/design.md) §8 / [`docs/ops-runbook.md`](../docs/ops-runbook.md).

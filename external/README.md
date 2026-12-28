# external/

Isolated environments for **external** predictors so their deps do not pollute the main `uv` lock.

| Path | Purpose |
|---|---|
| `openfpl/` | Subprocess runner + gitignored OpenFPL checkout |
| `tabicl/` | TabICL v2 runner (torch) + gitignored `checkpoints/` |

## OpenFPL

- Spec: `configs/models/openfpl_v1.yaml`
- Adapter: `fplt.models.external.openfpl`
- Ops runbook: [`docs/openfpl.md`](../docs/openfpl.md)

**Season floor:** only evaluate from **2024-25** onwards (trained through 2023-24). Opt in via `--with-openfpl` / `--openfpl-model-dir` on compare / eval-board — not in the default model list.

The large model weights live under `external/openfpl/OpenFPL/` (gitignored); first real score sparse-clones and `uv sync`s the runner.

## TabICL

- Specs: `configs/models/tabicl_direct_v1.yaml`, `configs/models/dc_layered_tabicl_minutes_v1.yaml`
- Adapter: `fplt.models.external.tabicl`; runner: `tabicl/run.py`
- The first real call runs `uv sync --frozen` here (torch, several GB) and the runner downloads the
  checkpoint from Hugging Face (`jingang/TabICL`, needs `huggingface.co` and its CDN) into
  `tabicl/checkpoints/`. Tests use `tests/fixtures/tabicl_stub.py` instead.
- CPU cost: about 3.5 minutes per gameweek with a 20k-row context and `n_estimators: 4` on 4 cores.

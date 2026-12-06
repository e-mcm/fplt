# tests/

Everything that lands on `main` is exercised here. Tests **never** touch the network — enforced with `pytest-socket`, randomised order (`pytest-randomly`; reproduce with `--randomly-seed=<n>`), per-test timeouts (`pytest-timeout`), and Hypothesis `ci`/`dev` profiles (`HYPOTHESIS_PROFILE`). See `AGENTS.md` §3.

| Path | Role |
|---|---|
| `unit/` | Library behaviour, edge cases, error paths |
| `contracts/` | `PointsPredictor` / component contracts **incl. leakage** |
| `integration/` | End-to-end wiring / library integration |
| `fixtures/` | Recorded gzipped API JSON (and CSV) per source |
| `builders.py` | Synthetic polars frames for unit tests |

## Commands

```bash
make check   # ruff + pyright + fast tests (`not slow`) + diff coverage
make test    # full suite + coverage gates
```

## Invariants

- Bug → regression test in the same PR (or before the fix).
- No quality assertions (MAE/RMSE/log-loss) in pytest — that lives in the backtester / ledger.
- Every scorer / metric / gate has a golden test on a tiny input with the expected value worked out by hand in the test (`unit/test_golden_*.py`); comparing code against a re-implementation of itself does not count.
- Metamorphic tests (`unit/test_metamorphic_*.py`, `contracts/test_metamorphic_predictors.py`) check relations under a transformed input: home/away mirror, a zero-minutes player, duplicated rows, row order. Build on `build_squad_league` with `with_duplicated_rows` / `with_shuffled_rows` / `add_zero_minutes_player` (`builders.py`). A known violation is a strict `xfail` naming the finding, removed with the fix.
- Mark >~2s tests with `@pytest.mark.slow`.
- Optimiser tests: constraint satisfaction on small known problems, not optimality on real data.
- New predictors must be registered so the parametrised contract suite picks them up.

## Agents

- Coverage floors: diff ≥95%, overall line+branch ≥90% (`AGENTS.md` §3).
- Prefer fixtures under `tests/fixtures/<source>/` over inventing one-off JSON in the test body when the payload is large.

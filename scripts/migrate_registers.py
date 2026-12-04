#!/usr/bin/env python3
"""Merge the two v1 registers into the one experiment register (model review B2c).

One-off migration: ``configs/evals/results/registry.yaml`` (written promote
calls) and the v1 idea register ``configs/experiments/register.yaml`` become
one ``ExperimentRegister`` (schema v2) at ``--out``. Leading ``#`` comment
lines of ``--out`` are kept. Logic lives in
``fplt.backtest.experiment_register.migrate_registers``.

Usage::

    uv run python scripts/migrate_registers.py
    uv run python scripts/migrate_registers.py --results old.yaml --ideas ideas.yaml \\
        --out register.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

import yaml

from fplt.backtest.experiment_register import (
    migrate_registers,
    write_experiment_register,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RESULTS = _REPO_ROOT / "configs" / "evals" / "results" / "registry.yaml"
_IDEAS = _REPO_ROOT / "configs" / "experiments" / "register.yaml"


def _mapping(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping")
    return cast(dict[str, Any], loaded)


def main(argv: list[str] | None = None) -> int:
    """Run the migration; return the process exit code."""
    parser = argparse.ArgumentParser(description="Merge the v1 registers (B2c).")
    parser.add_argument("--results", type=Path, default=_RESULTS)
    parser.add_argument("--ideas", type=Path, default=_IDEAS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    ideas = _mapping(args.ideas)
    if ideas.get("schema_version") != 1:
        print(f"{args.ideas} is not a v1 idea register", file=sys.stderr)
        return 1
    register = migrate_registers(_mapping(args.results), ideas)
    out = args.ideas if args.out is None else args.out
    write_experiment_register(register, out)
    print(f"wrote {len(register.entries)} record(s) to {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())

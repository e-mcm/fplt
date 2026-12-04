#!/usr/bin/env python3
"""Regenerate the results tables in docs/results.md from the register (B2c).

Rewrites the block between the generated markers in ``docs/results.md`` from
``configs/experiments/register.yaml``. ``--check`` writes nothing and exits 1
when the doc is stale. Logic lives in ``fplt.backtest.results_doc``.

Usage::

    uv run python scripts/render_results.py
    uv run python scripts/render_results.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fplt.backtest.experiment_register import (
    default_experiment_register_path,
    load_experiment_register,
)
from fplt.backtest.results_doc import (
    default_results_doc_path,
    render_results_tables,
    splice_generated,
)


def main(argv: list[str] | None = None) -> int:
    """Render (or check) docs/results.md; return the process exit code."""
    parser = argparse.ArgumentParser(description="Render docs/results.md (B2c).")
    parser.add_argument(
        "--register", type=Path, default=default_experiment_register_path()
    )
    parser.add_argument("--doc", type=Path, default=default_results_doc_path())
    parser.add_argument(
        "--check", action="store_true", help="Exit 1 if the doc is stale"
    )
    args = parser.parse_args(argv)
    current = args.doc.read_text(encoding="utf-8")
    generated = render_results_tables(load_experiment_register(args.register))
    updated = splice_generated(current, generated)
    if updated == current:
        print(f"{args.doc} is up to date")
        return 0
    if args.check:
        print(
            f"{args.doc} is stale; run uv run python scripts/render_results.py",
            file=sys.stderr,
        )
        return 1
    args.doc.write_text(updated, encoding="utf-8")
    print(f"wrote {args.doc}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())

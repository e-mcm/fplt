"""Paths for EvalSpec YAMLs kept as test fixtures after #463 migration."""

from __future__ import annotations

from pathlib import Path

from fplt.backtest.eval_spec import EvalSpec, load_eval_spec

FIXTURE_EVALS_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "evals"


def load_fixture_eval(name: str) -> EvalSpec:
    """Load an EvalSpec YAML from ``tests/fixtures/evals``."""
    return load_eval_spec(name, directory=FIXTURE_EVALS_DIR)

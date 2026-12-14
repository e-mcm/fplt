"""Nightly bench: the exp_component phase runs on a fresh builder world."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.nightly_bench import _exp_component_bench_payload


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_exp_component_bench_payload_on_fresh_dir(tmp_path: Path) -> None:
    """Regression: bench.yml failed nightly from 2026-12-08.

    The base spec declares ``competition_fixtures`` (F4 coverage, 95%), and
    the bench staged a bare ``build_league`` with no side sources. Running
    the payload end to end on an empty dir catches any declared source the
    bench world lacks, not only this one.
    """
    phases = _exp_component_bench_payload(tmp_path / "bench")
    assert set(phases) == {"exp_component"}
    assert phases["exp_component"] > 0.0

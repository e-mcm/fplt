"""post_gw wiring of error_attribution + signal_screen drivers (#485)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.automation import post_gw as pg
from fplt.automation.post_gw import AnalysisContext, run_post_gw
from fplt.loop.brief import build_brief as real_build_brief
from fplt.schemas.error_attribution import ErrorAttributionSchema
from fplt.schemas.signal_screen import SignalScreenSchema
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.post_gw_slate import scored_slate
from tests.unit.test_post_gw import (
    _SEASON,
    _build,
    _decisions_for,
    _ops,
    _write_gameweeks,
)


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


def _attr_rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": ["m"],
            "season": [_SEASON],
            "gw": [None],
            "position": ["MID"],
            "price_band": ["mid"],
            "component": ["minutes"],
            "metric": ["rps"],
            "gain": [0.01],
            "ci_lo": [0.0],
            "ci_hi": [0.02],
            "n": [10],
            "schema_version": [1],
        },
        schema_overrides={"gw": pl.Int64},
    )


def _screen_rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "covariate": ["x"],
            "component": ["points"],
            "source": ["staged"],
            "effect_size": [0.1],
            "se": [0.01],
            "ci_low": [0.08],
            "ci_high": [0.12],
            "p_value": [0.01],
            "q_value": [0.02],
            "n": [100],
            "rank": [1],
            "rejected": [True],
            "binned_delta": [None],
            "binned_ci_low": [None],
            "binned_ci_high": [None],
        },
        schema_overrides={
            "binned_delta": pl.Float64,
            "binned_ci_low": pl.Float64,
            "binned_ci_high": pl.Float64,
        },
    )


def _run(tmp_path: Path, *, gws: list[int], **kw: Any) -> Path:
    _write_gameweeks(tmp_path, checked=gws, n_fixtures_by_gw={g: 10 for g in gws})
    frames = [_decisions_for(gw=g) for g in gws]
    decisions = pl.concat(frames) if len(frames) > 1 else frames[0]
    res = run_post_gw(
        tmp_path,
        GWKey(_SEASON, gws[-1]),
        build=_build(),
        ops=_ops(),
        decisions=decisions,
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
        **kw,
    )
    assert res.run_id is not None
    return run_dir(tmp_path, res.run_id)


def test_no_driver_writes_empty_valid_tables(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pg, "resolve_error_attribution_driver", lambda: None)
    monkeypatch.setattr(pg, "resolve_signal_screen_driver", lambda: None)
    caplog.set_level(logging.INFO, logger=pg.logger.name)
    path = _run(tmp_path, gws=[1])
    for name, schema in (
        ("error_attribution", ErrorAttributionSchema),
        ("signal_screen", SignalScreenSchema),
    ):
        frame = pl.read_parquet(path / f"{name}.parquet")
        assert frame.is_empty()
        schema.validate(frame)
        assert f"post_gw {name}: no driver wired" in caplog.text
    assert (path / "brief.json").is_file()


def test_stub_drivers_written_and_passed_to_brief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    ctxs: list[AnalysisContext] = []

    def spy(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return real_build_brief(**kwargs)

    monkeypatch.setattr(pg, "build_brief", spy)

    def attr(ctx: AnalysisContext) -> pl.DataFrame:
        ctxs.append(ctx)
        return _attr_rows()

    path = _run(
        tmp_path,
        gws=[1, 2],
        error_attribution_driver=attr,
        signal_screen_driver=lambda _c: _screen_rows(),
    )
    assert pl.read_parquet(path / "error_attribution.parquet").height == 1
    assert pl.read_parquet(path / "signal_screen.parquet").height == 1
    assert seen["error_attribution"].height == 1
    assert seen["signal_screen"].height == 1
    assert ctxs[0].key == GWKey(_SEASON, 2)
    assert ctxs[0].n_scored_gws == 2
    assert ctxs[0].line == _ops().primary_line().line


def test_thin_history_skips_drivers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    called: list[int] = []

    def drv(_c: AnalysisContext) -> pl.DataFrame:
        called.append(1)
        return _attr_rows()

    path = _run(
        tmp_path, gws=[1], error_attribution_driver=drv, signal_screen_driver=drv
    )
    assert not called
    assert pl.read_parquet(path / "error_attribution.parquet").is_empty()
    assert pl.read_parquet(path / "signal_screen.parquet").is_empty()
    assert "thin history" in caplog.text


def test_driver_failure_and_invalid_output_degrade(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(_c: AnalysisContext) -> pl.DataFrame:
        raise RuntimeError("driver down")

    def bad(_c: AnalysisContext) -> pl.DataFrame:
        return pl.DataFrame({"covariate": ["x"]})

    path = _run(
        tmp_path,
        gws=[1, 2],
        error_attribution_driver=boom,
        signal_screen_driver=bad,
    )
    assert pl.read_parquet(path / "error_attribution.parquet").is_empty()
    assert pl.read_parquet(path / "signal_screen.parquet").is_empty()
    assert caplog.text.count("driver failed") == 2


def test_default_resolvers_are_live_drivers() -> None:
    assert callable(pg.resolve_error_attribution_driver())
    assert callable(pg.resolve_signal_screen_driver())


def test_lazy_resolution_used_when_no_explicit_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pg, "resolve_error_attribution_driver", lambda: lambda _c: _attr_rows()
    )
    path = _run(tmp_path, gws=[1, 2])
    assert pl.read_parquet(path / "error_attribution.parquet").height == 1

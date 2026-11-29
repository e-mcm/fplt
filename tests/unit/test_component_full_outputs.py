"""Full-fidelity component outputs on predict runs (#523, toolkit §2.2)."""

from __future__ import annotations

import logging
from dataclasses import replace

import polars as pl
import pytest

from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.distributions import MINUTE_BINS
from fplt.models.predictions import empty_predictions
from fplt.models.spec import load_model_specs
from fplt.optimise.component_tables import (
    RunComponentTables,
    build_run_component_tables,
)
from fplt.optimise.explain import LayeredExplainParts, layered_explain_parts
from fplt.schemas.components import MINUTE_BUCKETS
from fplt.store.api import Store
from fplt.store.runs import run_dir, write_predict_run
from fplt.types import GWKey
from tests.builders import build_league
from tests.unit.test_component_tables import _SEASON, _parts


class _Other:
    def predict(self, _view, asked):
        rows = [
            {
                "player_key": int(k),
                "fixture_id": int(f),
                "minutes_bucket": b,
                "bonus": 0.5,
                "saves": 0.25,
                "cards": -0.25,
                "defensive_contribution": 0.25,
                "other": 0.0,
            }
            for k, f in asked.select("player_key", "fixture_id").iter_rows()
            for b in MINUTE_BUCKETS
        ]
        return pl.DataFrame(rows)


def _tables(tmp_path, parts: LayeredExplainParts) -> RunComponentTables:
    store = build_league(DataStore(tmp_path))
    as_of = GWKey(_SEASON, 2)
    return build_run_component_tables(
        PITData(store).view(as_of),
        parts=parts,
        horizon=[as_of],
        run_id="r_full",
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
    )


def test_full_outputs_match_summaries(tmp_path) -> None:
    tables = _tables(tmp_path, replace(_parts(home=2, away=1), other=_Other()))
    assert tables.scoreline_pmf is not None
    assert tables.minutes_pmf is not None
    assert tables.other is not None
    cell = tables.scoreline_pmf.row(0, named=True)
    assert (cell["home_goals"], cell["away_goals"], cell["probability"]) == (2, 1, 1.0)
    sums = tables.minutes_pmf.group_by("player_key", "fixture_id").agg(
        pl.col("probability").sum().alias("p"),
        (pl.col("probability") * pl.col("minutes_bin")).sum().alias("xm"),
    )
    assert sums["p"].to_list() == pytest.approx([1.0] * sums.height)
    joined = sums.join(tables.minutes, on=["player_key", "fixture_id"])
    assert joined["xm"].to_list() == pytest.approx(joined["xmins"].to_list())
    assert set(tables.minutes_pmf["minutes_bin"]) <= set(MINUTE_BINS.tolist())
    assert tables.other.height == tables.minutes.height * 3
    assert set(tables.other["total"].to_list()) == {0.75}
    assert (tables.other["horizon"] == 0).all()


def test_no_other_component_leaves_other_none(tmp_path) -> None:
    tables = _tables(tmp_path, _parts())
    assert tables.other is None
    assert tables.scoreline_pmf is not None


def test_build_failure_degrades_to_summaries(tmp_path, caplog) -> None:
    class _Broken:
        def predict(self, _view, _asked):
            raise RuntimeError("boom")

    with caplog.at_level(logging.WARNING, logger="fplt.optimise.component_tables"):
        tables = _tables(tmp_path, replace(_parts(), other=_Broken()))
    assert tables.scoreline_pmf is None
    assert tables.other is None
    assert tables.minutes.height > 0
    assert "full component outputs skipped" in caplog.text


def test_layered_parts_expose_other_model() -> None:
    class _Model:
        score_model = object()
        minutes_model = object()
        involvement_model = object()
        other_model = "o"

    parts = layered_explain_parts(_Model())
    assert parts is not None
    assert parts.other == "o"


def _builder(store, as_of):
    return lambda run_id: build_run_component_tables(
        PITData(store).view(as_of),
        parts=replace(_parts(), other=_Other()),
        horizon=[as_of],
        run_id=run_id,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
    )


def _write(tmp_path):
    store = build_league(DataStore(tmp_path))
    as_of = GWKey(_SEASON, 2)
    return write_predict_run(
        tmp_path,
        spec=load_model_specs()["rolling_mean_v1"],
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
        components_for_run_id=_builder(store, as_of),
    )


def test_write_predict_run_persists_full_outputs(tmp_path) -> None:
    manifest = _write(tmp_path)
    root = run_dir(tmp_path, manifest.run_id) / "predictions" / "components"
    for name in ("scoreline_pmf", "minutes_pmf", "other"):
        assert pl.read_parquet(root / f"{name}.parquet").height > 0
    assert Store(tmp_path).load("other", run=manifest).collect().height > 0


def test_failing_full_output_writer_does_not_break_run(
    tmp_path, monkeypatch, caplog
) -> None:
    from fplt.store import runs as runs_mod

    real = runs_mod.RunWriter.write_parquet

    def _flaky(self, rel, frame, *args, **kwargs):
        if rel in {
            "predictions/components/scoreline_pmf.parquet",
            "predictions/components/other.parquet",
        }:
            raise OSError("disk full")
        return real(self, rel, frame, *args, **kwargs)

    monkeypatch.setattr(runs_mod.RunWriter, "write_parquet", _flaky)
    with caplog.at_level(logging.WARNING, logger="fplt.store.runs"):
        manifest = _write(tmp_path)
    root = run_dir(tmp_path, manifest.run_id)
    assert (root / "_SUCCESS").exists()
    assert (root / "predictions" / "components" / "minutes.parquet").exists()
    assert (root / "predictions" / "components" / "minutes_pmf.parquet").exists()
    assert not (root / "predictions" / "components" / "other.parquet").exists()
    assert caplog.text.count("could not write") == 2

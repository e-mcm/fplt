"""Run manifests record required inputs absent from their build (B1)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import polars as pl
import pytest

from fplt.data.store import DataStore
from fplt.models.predictions import empty_predictions
from fplt.models.spec import load_model_specs
from fplt.store.builds import build_from_staged, load_build_manifest
from fplt.store.fingerprint import required_tables
from fplt.store.runs import (
    MISSING_INPUTS_TAG,
    missing_build_inputs,
    write_plan_run,
    write_predict_run,
)
from fplt.types import GWKey
from tests.builders import build_league

_SEASON = "2024-25"


def _plan_frame(model_id: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": [model_id],
            "as_of_season": [_SEASON],
            "as_of_gw": [1],
            "target_gw": [1],
            "step": [0],
            "player_key": [1],
            "position": ["MID"],
            "team_key": [1],
            "in_xi": [True],
            "captain": [True],
            "vice": [False],
            "bought": [False],
            "sold": [False],
            "xpts": [1.0],
            "hit": [0.0],
        }
    )


def _league_build(tmp_path: Path, *, drop: str | None = None) -> tuple[DataStore, str]:
    store = build_league(DataStore(tmp_path))
    if drop is not None:
        shutil.rmtree(store.path(drop).parent)
    manifest = build_from_staged(tmp_path, code_sha="test")
    return store, manifest.build_id


def test_predict_run_tags_tables_missing_from_build(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, build_id = _league_build(tmp_path, drop="fixtures")
    spec = load_model_specs()["rolling_mean_v1"]
    expected = sorted(
        required_tables(spec) - set(load_build_manifest(tmp_path, build_id).tables)
    )
    assert "fixtures" in expected
    as_of = GWKey(_SEASON, 2)
    with caplog.at_level(logging.WARNING, logger="fplt.store.runs"):
        manifest = write_predict_run(
            tmp_path,
            spec=spec,
            as_of=as_of,
            deadline_utc=store.deadline(as_of),
            horizon=1,
            frame=empty_predictions(),
        )
    assert manifest.build_id == build_id
    assert manifest.tags[MISSING_INPUTS_TAG] == ",".join(expected)
    assert "required inputs missing from build" in caplog.text
    assert missing_build_inputs(tmp_path, spec, None) == expected


def test_plan_run_keeps_caller_tags_and_adds_missing(tmp_path: Path) -> None:
    store, build_id = _league_build(tmp_path, drop="fixtures")
    spec = load_model_specs()["rolling_mean_v1"]
    as_of = GWKey(_SEASON, 1)
    manifest = write_plan_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=_plan_frame(spec.model_id),
        build_id=build_id,
        tags={"squad_source": "public"},
    )
    assert manifest.tags["squad_source"] == "public"
    assert "fixtures" in manifest.tags[MISSING_INPUTS_TAG].split(",")


def test_complete_build_adds_no_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, build_id = _league_build(tmp_path)
    present = set(load_build_manifest(tmp_path, build_id).tables)
    monkeypatch.setattr("fplt.store.fingerprint.required_tables", lambda _spec: present)
    spec = load_model_specs()["rolling_mean_v1"]
    as_of = GWKey(_SEASON, 2)
    manifest = write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
        build_id=build_id,
    )
    assert MISSING_INPUTS_TAG not in manifest.tags


def test_no_local_build_or_unknown_build_means_nothing_missing(
    tmp_path: Path,
) -> None:
    spec = load_model_specs()["rolling_mean_v1"]
    assert missing_build_inputs(tmp_path, spec, None) == []
    assert missing_build_inputs(tmp_path, spec, "nope") == []
    store = build_league(DataStore(tmp_path))
    as_of = GWKey(_SEASON, 2)
    manifest = write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
    )
    assert manifest.build_id is None
    assert MISSING_INPUTS_TAG not in manifest.tags


@pytest.mark.parametrize("run_type", ["predict", "plan"])
def test_official_runs_never_carry_missing_inputs(
    tmp_path: Path, run_type: str
) -> None:
    """F6 (step 30): official runs gate on F4 coverage instead of the B1 tag."""
    store, _build_id = _league_build(tmp_path, drop="fixtures")
    spec = load_model_specs()["rolling_mean_v1"]
    as_of = GWKey(_SEASON, 2)
    if run_type == "predict":
        manifest = write_predict_run(
            tmp_path,
            spec=spec,
            as_of=as_of,
            deadline_utc=store.deadline(as_of),
            horizon=1,
            frame=empty_predictions(),
            kind="official",
            checkpoint="T-90m",
        )
    else:
        manifest = write_plan_run(
            tmp_path,
            spec=spec,
            as_of=as_of,
            deadline_utc=store.deadline(as_of),
            horizon=1,
            frame=_plan_frame(spec.model_id),
            kind="official",
            checkpoint="T-90m",
            line="main",
            squad_mode="real",
        )
    assert MISSING_INPUTS_TAG not in manifest.tags

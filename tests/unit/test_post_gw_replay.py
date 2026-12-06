"""Post-GW replay producer (#40): replay predict runs from T−90m PIT views."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import polars as pl
import pytest

from fplt.automation import post_gw_replay as replay
from fplt.automation.post_gw_replay import (
    DEGRADED_INPUTS_TAG,
    REPLAY_HORIZON,
    STATUS_FLAGS_DEGRADED,
    ReplayRun,
    replay_forecasts,
    replay_tags,
    status_flags_degraded,
)
from fplt.data.pit import PITView
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.store.builds import build_from_staged, load_build_manifest
from fplt.store.fingerprint import run_fingerprint
from fplt.store.push import load_run_manifest
from fplt.store.runs import REPLAY_SOURCE, SOURCE_TAG, is_replay_run
from fplt.types import GWKey
from tests.builders import build_league

_SEASON = "2024-25"
_LATER = datetime(2030, 1, 1, tzinfo=UTC)
_SPEC = "rolling_mean_v1"


def _league(tmp_path: Path) -> tuple[DataStore, str]:
    store = build_league(DataStore(tmp_path))
    return store, build_from_staged(tmp_path, code_sha="test").build_id


def _replay_fp(tmp_path: Path, build_id: str, gw: int) -> str:
    return run_fingerprint(
        spec=load_model_specs()[_SPEC],
        build=load_build_manifest(tmp_path, build_id),
        target_gw=GWKey(_SEASON, gw),
        run_type="predict",
        kind="adhoc",
        mode="backtest",
    )


class _StatusView:
    """Minimal stand-in exposing ``latest`` over a fixed status frame."""

    def __init__(self, frame: pl.DataFrame) -> None:
        self._frame = frame

    def latest(self, name: str, by: list[str]) -> pl.LazyFrame:
        assert name == "player_status"
        assert by == ["season", "player_key"]
        return self._frame.lazy()


def _status(rows: list[tuple[str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": [season for season, _ in rows],
            "player_key": list(range(len(rows))),
            "source": [source for _, source in rows],
        },
        schema={"season": pl.Utf8, "player_key": pl.Int64, "source": pl.Utf8},
    )


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([], True),
        ([(_SEASON, "vaastav"), (_SEASON, "vaastav")], True),
        ([(_SEASON, "vaastav"), (_SEASON, "fpl_api")], False),
        # Another season's live rows do not make this season live.
        ([(_SEASON, "vaastav"), ("2023-24", "fpl_api")], True),
    ],
)
def test_status_flags_degraded(rows: list[tuple[str, str]], expected: bool) -> None:
    view = cast(PITView, _StatusView(_status(rows)))
    assert status_flags_degraded(view, _SEASON) is expected


def test_replay_tags() -> None:
    assert replay_tags(degraded=False) == {SOURCE_TAG: REPLAY_SOURCE}
    assert replay_tags(degraded=True) == {
        SOURCE_TAG: REPLAY_SOURCE,
        DEGRADED_INPUTS_TAG: STATUS_FLAGS_DEGRADED,
    }


def test_replay_writes_backtest_run_and_is_idempotent(tmp_path: Path) -> None:
    _store, build_id = _league(tmp_path)
    first = replay_forecasts(
        tmp_path,
        season=_SEASON,
        gws=[2, 2],
        spec_name=_SPEC,
        build_id=build_id,
        now=_LATER,
    )
    assert len(first) == 1
    run = first[0]
    assert run.key == GWKey(_SEASON, 2)
    assert not run.reused
    assert not run.degraded  # build_league status rows are fpl_api
    assert run.run_id is not None
    manifest = load_run_manifest(tmp_path, run.run_id)
    assert manifest.mode == "backtest"
    assert manifest.kind == "adhoc"
    assert manifest.horizon == REPLAY_HORIZON
    assert manifest.checkpoint is None
    assert manifest.fp == _replay_fp(tmp_path, build_id, 2)
    assert is_replay_run(manifest)
    assert DEGRADED_INPUTS_TAG not in manifest.tags
    rows = pl.read_parquet(
        tmp_path / "runs" / f"run={run.run_id}" / "predictions/player_fixture.parquet"
    )
    assert rows.height > 0
    assert set(rows.get_column("run_kind")) == {"backtest"}

    again = replay_forecasts(
        tmp_path,
        season=_SEASON,
        gws=[2],
        spec_name=_SPEC,
        build_id=build_id,
        now=_LATER,
    )
    assert again == [ReplayRun(run.key, run.run_id, reused=True, degraded=False)]


def test_replay_skips_fp_known_only_remotely(tmp_path: Path) -> None:
    _store, build_id = _league(tmp_path)
    remote = {f"fp={_replay_fp(tmp_path, build_id, 2)}.json"}
    out = replay_forecasts(
        tmp_path,
        season=_SEASON,
        gws=[2],
        spec_name=_SPEC,
        build_id=build_id,
        remote_by_fp=remote,
        now=_LATER,
    )
    assert out == [ReplayRun(GWKey(_SEASON, 2), None, reused=True, degraded=False)]
    assert not list((tmp_path / "runs").glob("run=*"))


def test_replay_predicts_at_t90_with_replay_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, build_id = _league(tmp_path)
    monkeypatch.setattr(replay, "status_flags_degraded", lambda *_a: True)
    calls: list[dict[str, Any]] = []

    def fake_predict(_data_dir: Path, spec_name: str, **kwargs: Any) -> str:
        calls.append({"spec_name": spec_name, **kwargs})
        return f"r_{kwargs['key'].gw}"

    monkeypatch.setattr(replay, "_slate_predict", fake_predict)
    out = replay_forecasts(
        tmp_path,
        season=_SEASON,
        gws=[2, 1],
        spec_name=_SPEC,
        build_id=build_id,
        now=_LATER,
    )
    assert [r.key.gw for r in out] == [1, 2]
    assert all(r.degraded and not r.reused for r in out)
    for call in calls:
        key = call["key"]
        assert call["spec_name"] == _SPEC
        assert call["cutoff"] == store.deadline(key) - timedelta(minutes=90)
        assert call["mode"] == "backtest"
        assert call["kind"] == "adhoc"
        assert call["horizon"] == REPLAY_HORIZON
        assert call["write_pmf"] is True
        assert call["checkpoint"] is None
        assert call["prod_tag"] is None
        assert call["build_id"] == build_id
        assert call["fp"] == _replay_fp(tmp_path, build_id, key.gw)
        assert call["tags"] == replay_tags(degraded=True)


def test_replay_rejects_unknown_spec(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown model spec"):
        replay_forecasts(
            tmp_path, season=_SEASON, gws=[1], spec_name="nope", now=_LATER
        )


def test_replay_rejects_gw_before_its_deadline(tmp_path: Path) -> None:
    store, build_id = _league(tmp_path)
    early = store.deadline(GWKey(_SEASON, 2)) - timedelta(days=1)
    with pytest.raises(ValueError, match="deadline not passed"):
        replay_forecasts(
            tmp_path,
            season=_SEASON,
            gws=[2],
            spec_name=_SPEC,
            build_id=build_id,
            now=early,
        )


def test_slate_predict_rewinds_view_to_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cutoff`` rewinds the PIT view; ``mode`` reaches ledger rows and the run."""
    from fplt.automation import official_slate
    from fplt.models.predictions import empty_predictions

    store, build_id = _league(tmp_path)
    key = GWKey(_SEASON, 2)
    cutoff = store.deadline(key) - timedelta(minutes=90)
    seen: dict[str, Any] = {}

    class _Model:
        def predict(self, view: PITView, horizon: object) -> pl.DataFrame:
            seen["predict_cutoff"] = view.cutoff
            return empty_predictions()

    def fake_fit(*args: Any, **_k: Any) -> _Model:
        seen["fit_cutoff"] = args[3].cutoff
        return _Model()

    def fake_ledger(_p: object, _v: object, _k: object, run_kind: str) -> Any:
        seen["run_kind"] = run_kind
        return empty_predictions()

    def fake_write(*_a: Any, **kwargs: Any) -> Any:
        seen["mode"] = kwargs["mode"]
        seen["tags"] = kwargs["tags"]
        return type("M", (), {"run_id": "pred-1"})()

    monkeypatch.setattr(official_slate, "fit_or_load_predictor", fake_fit)
    monkeypatch.setattr(official_slate, "require_scored_predictions", lambda *_a: None)
    monkeypatch.setattr(official_slate, "ledger_rows", fake_ledger)
    monkeypatch.setattr(official_slate, "component_builder_for", lambda *a, **k: None)
    monkeypatch.setattr(official_slate, "write_predict_run", fake_write)
    run_id = official_slate._slate_predict(  # noqa: SLF001 - replay entry point
        tmp_path,
        _SPEC,
        key=key,
        horizon=1,
        checkpoint=None,
        build_id=build_id,
        fp="f" * 64,
        prod_tag=None,
        build=load_build_manifest(tmp_path, build_id),
        kind="adhoc",
        purpose="replay",
        write_pmf=False,
        mode="backtest",
        cutoff=cutoff,
        tags={SOURCE_TAG: REPLAY_SOURCE},
    )
    assert run_id == "pred-1"
    assert seen == {
        "fit_cutoff": cutoff,
        "predict_cutoff": cutoff,
        "run_kind": "backtest",
        "mode": "backtest",
        "tags": {SOURCE_TAG: REPLAY_SOURCE},
    }

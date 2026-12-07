"""Rolling-mean and ep_next baselines stay inside the point-in-time view."""

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.data.coverage import MissingDataError
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.baselines import EpNextPredictor, RollingMeanPredictor
from fplt.models.spec import ModelSpec, get_model, load_model_specs
from fplt.schemas.predictions import PredictionSchema
from fplt.types import GWKey
from tests.builders import build_league

_AS_OF = GWKey("2024-25", 2)
_LATER = datetime(2024, 8, 23, 16, tzinfo=UTC)


def _view(tmp_path: Path) -> tuple[DataStore, PITData]:
    store = build_league(DataStore(tmp_path))
    return store, PITData(store)


def _spec(kind: str, **params: object) -> ModelSpec:
    return ModelSpec(name=kind, kind=kind, params=params)


def test_registry_matches_the_yaml_specs() -> None:
    import fplt.models.baselines  # noqa: F401

    specs = load_model_specs()
    assert get_model(specs["rolling_mean_v1"].kind) is RollingMeanPredictor
    assert get_model(specs["ep_next_v1"].kind) is EpNextPredictor


def test_ep_next_floor_matches_its_own_coverage_check() -> None:
    """ep_next_v1 reads only at predict; its ep_next floor is the model's 1.0."""
    sources = load_model_specs()["ep_next_v1"].data_sources
    assert {table: src.train_coverage for table, src in sources.items()} == {
        "player_status": None,
        "players": None,
        "fixtures": None,
    }
    assert sources["player_status"].predict_coverage == 1.0
    assert "ep_next" in sources["player_status"].columns


def test_rolling_mean_uses_only_visible_appearances(tmp_path: Path) -> None:
    store, data = _view(tmp_path)
    store.write(
        "player_fixture_stats",
        store.read("player_fixture_stats")
        .head(1)
        .with_columns(
            pl.lit(0).alias("total_points"),
            pl.lit(datetime(2024, 8, 10, tzinfo=UTC)).alias("available_at"),
        ),
    )
    view = data.view(_AS_OF)
    wide = RollingMeanPredictor(_spec("rolling_mean", window=5))
    wide.fit(view)
    got = wide.predict(view, [_AS_OF]).sort("player_key")
    assert got["xpts"].to_list() == [4.0, 2.0]
    narrow = RollingMeanPredictor(_spec("rolling_mean", window=1))
    narrow.fit(view)
    latest = narrow.predict(view, [_AS_OF]).filter(pl.col("player_key") == 100)
    assert latest["xpts"].to_list() == [8.0]
    assert wide.predict(view, [GWKey("2024-25", 3)]).is_empty()


def test_double_gameweek_emits_two_rows(tmp_path: Path) -> None:
    store, data = _view(tmp_path)
    extra = (
        store.read("fixtures")
        .filter(pl.col("fixture_id") == 2)
        .with_columns(
            pl.lit(3).alias("fixture_id"),
            pl.lit(3).alias("team_h_key"),
            pl.lit(7).alias("team_a_key"),
        )
    )
    store.write("fixtures", extra)
    view = data.view(_AS_OF)
    model = RollingMeanPredictor(_spec("rolling_mean", window=5))
    model.fit(view)
    rows = model.predict(view, [_AS_OF]).filter(pl.col("player_key") == 100)
    assert sorted(rows["fixture_id"].to_list()) == [2, 3]


class _Recording:
    """``TableSource`` that remembers every table name asked for."""

    def __init__(self, inner: DataStore) -> None:
        self.inner = inner
        self.seen: set[str] = set()

    def table(self, name: str) -> pl.LazyFrame:
        self.seen.add(name)
        return self.inner.table(name)

    def deadline(self, gw: GWKey) -> datetime:
        return self.inner.deadline(gw)


def _ep_next(view: PITView, horizon: list[GWKey] | None = None) -> pl.DataFrame:
    model = EpNextPredictor(_spec("ep_next"))
    model.fit(view)
    return model.predict(view, horizon or [_AS_OF]).sort("player_key", "fixture_id")


def _vaastav_status(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        pl.lit("vaastav").alias("source"),
        pl.lit(None).cast(pl.Float64).alias("ep_next"),
    )


def test_ep_next_reads_status_only_at_predict(tmp_path: Path) -> None:
    # Bug kind meaning: fit used to snapshot ep_next, so a refit-never
    # backtest or a reused artifact predicted from a stale capture.
    store, data = _view(tmp_path)
    cutoff = data.view(_AS_OF).cutoff
    fit, predict = _Recording(store), _Recording(store)
    model = EpNextPredictor(_spec("ep_next"))
    model.fit(PITView(as_of=_AS_OF, cutoff=cutoff, _source=fit))
    view = PITView(as_of=_AS_OF, cutoff=cutoff, _source=predict)
    got = model.predict(view, [_AS_OF]).sort("player_key")
    assert fit.seen == set()
    assert "player_status" in predict.seen
    assert got["xpts"].to_list() == [6.5, 4.0]


def test_ep_next_uses_the_status_visible_at_predict(tmp_path: Path) -> None:
    store, data = _view(tmp_path)
    model = EpNextPredictor(_spec("ep_next"))
    model.fit(data.view(GWKey("2024-25", 1)))
    store.write(
        "player_status",
        store.read("player_status").with_columns(
            pl.lit(datetime(2024, 8, 20, tzinfo=UTC)).alias("available_at"),
            pl.lit(1.5).alias("ep_next"),
        ),
    )
    got = model.predict(data.view(_AS_OF), [_AS_OF])
    assert got["xpts"].to_list() == [1.5, 1.5]


def test_ep_next_raises_when_the_latest_status_is_vaastav(tmp_path: Path) -> None:
    store, data = _view(tmp_path)
    got = _ep_next(data.view(_AS_OF))
    assert got["xpts"].to_list() == [6.5, 4.0]
    assert got["xpts_sd"].to_list() == [None, None]

    degraded = _vaastav_status(store.read("player_status")).with_columns(
        pl.lit(_LATER).alias("available_at"),
    )
    store.write("player_status", degraded)
    with pytest.raises(MissingDataError) as caught:
        _ep_next(data.view(_AS_OF))
    err = caught.value
    assert (err.table, err.column, err.season, err.gw) == (
        "player_status",
        "ep_next",
        "2024-25",
        2,
    )
    assert (err.coverage, err.required) == (0.0, 1.0)


def test_ep_next_raises_on_a_past_vaastav_season(tmp_path: Path) -> None:
    # Bug kind meaning: every pre-snapshot season returned zero rows silently.
    store, _data = _view(tmp_path)
    vaastav = DataStore(tmp_path / "vaastav")
    for name in ("teams", "players", "gameweeks", "fixtures"):
        vaastav.write(
            name, store.read(name).with_columns(pl.lit("vaastav").alias("source"))
        )
    vaastav.write("player_status", _vaastav_status(store.read("player_status")))
    with pytest.raises(MissingDataError, match=r"2024-25 GW2"):
        _ep_next(PITData(vaastav).view(_AS_OF))


def test_ep_next_raises_on_a_null_value(tmp_path: Path) -> None:
    # Bug kind meaning: fill_null(0) turned a missing ep_next into 0 xpts.
    store, data = _view(tmp_path)
    store.write(
        "player_status",
        store.read("player_status")
        .filter(pl.col("player_key") == 200)
        .with_columns(
            pl.lit(_LATER).alias("available_at"),
            pl.lit(None).cast(pl.Float64).alias("ep_next"),
        ),
    )
    with pytest.raises(MissingDataError, match=r"50\.0%") as caught:
        _ep_next(data.view(_AS_OF))
    assert caught.value.coverage == 0.5


def test_ep_next_ignores_prior_season_snapshots(tmp_path: Path) -> None:
    # The view holds every past season; last season's fpl_api status for the
    # same players must not add a second row per fixture (bug kind: grain).
    store, data = _view(tmp_path)
    prior = store.read("player_status").with_columns(
        pl.lit("2023-24").alias("season"),
        pl.lit(datetime(2024, 5, 20, tzinfo=UTC)).alias("available_at"),
        pl.lit(1.0).alias("ep_next"),
    )
    store.write("player_status", prior)
    got = _ep_next(data.view(_AS_OF))
    assert got.select("player_key", "fixture_id", "xpts").to_dicts() == [
        {"player_key": 100, "fixture_id": 2, "xpts": 6.5},
        {"player_key": 200, "fixture_id": 2, "xpts": 4.0},
    ]


def test_ep_next_needs_current_season_snapshots(tmp_path: Path) -> None:
    # Only last season's fpl_api status is visible: raise, never stale rows.
    store, _data = _view(tmp_path)
    moved = store.read("player_status").with_columns(pl.lit("2023-24").alias("season"))
    other = DataStore(tmp_path / "prior_only")
    for name in ("teams", "players", "gameweeks", "fixtures"):
        other.write(name, store.read(name))
    other.write("player_status", moved)
    with pytest.raises(MissingDataError, match=r"covers 0\.0%"):
        _ep_next(PITData(other).view(_AS_OF))


def test_ep_next_predicts_vaastav_fixtures_from_live_status(tmp_path: Path) -> None:
    # ep_next comes from the player's status; a fixture's source is no reason
    # to drop its rows.
    store, data = _view(tmp_path)
    later = (
        store.read("fixtures")
        .filter(pl.col("fixture_id") == 2)
        .with_columns(
            pl.lit("vaastav").alias("source"),
            pl.lit(_LATER).alias("available_at"),
        )
    )
    store.write("fixtures", later)
    assert _ep_next(data.view(_AS_OF))["xpts"].to_list() == [6.5, 4.0]


def _double_gw2(store: DataStore) -> None:
    store.write(
        "fixtures",
        store.read("fixtures")
        .filter(pl.col("fixture_id") == 2)
        .with_columns(pl.lit(3).alias("fixture_id")),
    )


def test_ep_next_splits_a_double_gameweek(tmp_path: Path) -> None:
    # Bug kind grain: ep_next is one value for the whole gameweek and was
    # copied onto both fixtures, so the player-GW sum doubled.
    store, data = _view(tmp_path)
    _double_gw2(store)
    got = _ep_next(data.view(_AS_OF))
    assert got.select("player_key", "fixture_id", "xpts").to_dicts() == [
        {"player_key": 100, "fixture_id": 2, "xpts": 3.25},
        {"player_key": 100, "fixture_id": 3, "xpts": 3.25},
        {"player_key": 200, "fixture_id": 2, "xpts": 2.0},
        {"player_key": 200, "fixture_id": 3, "xpts": 2.0},
    ]


def test_ep_next_gives_each_target_gameweek_the_same_total(tmp_path: Path) -> None:
    # GW1 has one fixture and GW2 two: each target gameweek sums to ep_next.
    store, data = _view(tmp_path)
    _double_gw2(store)
    got = _ep_next(data.view(GWKey("2024-25", 1)), [GWKey("2024-25", 1), _AS_OF])
    totals = (
        got.group_by("target_gw", "player_key")
        .agg(pl.col("xpts").sum())
        .sort("target_gw", "player_key")
    )
    assert totals["xpts"].to_list() == [6.5, 4.0, 6.5, 4.0]
    assert got.height == 6


def test_ep_next_blank_horizon_is_empty(tmp_path: Path) -> None:
    # No fixture to score is not missing data, even with no status at all.
    store, _data = _view(tmp_path)
    other = DataStore(tmp_path / "no_status")
    for name in ("teams", "players", "gameweeks", "fixtures"):
        other.write(name, store.read(name))
    assert _ep_next(PITData(other).view(_AS_OF), [GWKey("2024-25", 3)]).is_empty()


def test_save_load_and_prediction_write_once(tmp_path: Path) -> None:
    _store, data = _view(tmp_path)
    view = data.view(_AS_OF)
    spec = _spec("rolling_mean", window=5)
    model = RollingMeanPredictor(spec)
    model.fit(view)
    expected = model.predict(view, [_AS_OF])
    artifact = tmp_path / "artifact"
    model.save(artifact)
    restored = RollingMeanPredictor.load(artifact, spec)
    keys = ["player_key", "fixture_id"]
    got = restored.predict(view, [_AS_OF]).sort(keys)
    assert got.equals(expected.sort(keys))
    with pytest.raises(FileExistsError):
        model.save(artifact)
    checked = PredictionSchema.validate(expected)
    assert checked.height == expected.height

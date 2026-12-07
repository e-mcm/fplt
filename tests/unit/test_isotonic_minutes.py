"""Isotonic P(played) / P(≥60) recalibration wrapper (A2b)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import fplt.models.components.minutes  # noqa: F401 — registers components
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.components.minutes.isotonic import (
    IsotonicMinutes,
    MinutesCalibration,
    calibration_deadlines,
    clear_calibration_cache,
    fit_isotonic,
    played_and_long,
    recalibrate_minutes,
)
from fplt.models.distributions import MINUTE_BINS, MinutesDist
from fplt.models.spec import (
    ModelSpec,
    get_component,
    load_model_specs,
    register_component,
)
from fplt.models.spec_identity import without_data_sources as _undeclared
from fplt.types import GWKey

_ZERO_STATS = (
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "saves",
    "bonus",
    "yellow_cards",
    "red_cards",
    "own_goals",
    "penalties_saved",
    "penalties_missed",
    "total_points",
)
_PLAYERS = 10


class _ConstMinutes:
    """Stub base: P(played) 0.5 (player 99 hard-zero); records each fit cutoff."""

    can_read: ClassVar[frozenset[str]] = frozenset()
    fits: ClassVar[list[datetime]] = []

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    def fit(self, view: PITView) -> None:
        _ConstMinutes.fits.append(view.cutoff)

    def predict(self, view: PITView, player_fixtures: pl.DataFrame) -> MinutesDist:
        del view
        keys = player_fixtures.select("player_key", "fixture_id")
        row = np.zeros(len(MINUTE_BINS))
        row[0] = 0.5
        row[int(np.flatnonzero(MINUTE_BINS == 30)[0])] = 0.2
        row[int(np.flatnonzero(MINUTE_BINS == 90)[0])] = 0.3
        pmf = np.tile(row, (keys.height, 1))
        zero = (keys["player_key"] == 99).to_numpy()
        pmf[zero] = 0.0
        pmf[zero, 0] = 1.0
        return MinutesDist(keys, MINUTE_BINS, pmf)


register_component("test_const_minutes")(_ConstMinutes)


def _spec(**params: object) -> ModelSpec:
    return ModelSpec(
        name="isotonic_test",
        kind="isotonic_minutes",
        params={"calibration_every": 2, "min_count": 20, **params},
        components={"base": ModelSpec(name="const", kind="test_const_minutes")},
    )


def _deadline(season: str, gw: int) -> datetime:
    year = int(season[:4])
    return datetime(year, 8, 10, 10, tzinfo=UTC) + timedelta(days=7 * (gw - 1))


def _store(
    root: Path, *, seasons: tuple[str, ...] = ("2023-24", "2024-25")
) -> DataStore:
    """Two seasons of 6 GWs; 80% of the 10 players play, 30% play 60+."""
    store = DataStore(root)
    gw_rows: list[dict[str, object]] = []
    stat_rows: list[dict[str, object]] = []
    for season in seasons:
        for gw in range(1, 7):
            deadline = _deadline(season, gw)
            gw_rows.append(
                {
                    "season": season,
                    "gw": gw,
                    "deadline_time": deadline,
                    "finished": True,
                    "data_checked": True,
                    "available_at": datetime(int(season[:4]), 7, 1, tzinfo=UTC),
                    "source": "fpl_api",
                }
            )
            for player in range(1, _PLAYERS + 1):
                minutes = 0 if player <= 2 else (90 if player <= 5 else 20)
                stat_rows.append(
                    {
                        "season": season,
                        "gw": gw,
                        "player_key": player,
                        "fixture_id": 100 * gw + 1,
                        "minutes": minutes,
                        "starts": int(minutes >= 60),
                        "available_at": deadline + timedelta(days=2),
                        "source": "fpl_api",
                        **{name: 0 for name in _ZERO_STATS},
                    }
                )
    store.write("gameweeks", pl.DataFrame(gw_rows))
    store.write("player_fixture_stats", pl.DataFrame(stat_rows))
    return store


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    clear_calibration_cache()
    _ConstMinutes.fits.clear()


def test_isotonic_fit_is_monotone_and_pools_violators() -> None:
    fitted = fit_isotonic(
        np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.0, 1.0, 0.0, 1.0])
    )
    # 0.2 / 0.3 violate order → pooled to 0.5 at x = 0.25.
    assert fitted.x.tolist() == pytest.approx([0.1, 0.25, 0.4])
    assert fitted.y.tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert fitted(np.array([0.0, 0.25, 0.9])).tolist() == pytest.approx([0.0, 0.5, 1.0])


def test_isotonic_fit_pools_ties_and_honours_weights() -> None:
    fitted = fit_isotonic(
        np.array([0.5, 0.5, 0.7]),
        np.array([0.0, 1.0, 1.0]),
        np.array([3.0, 1.0, 1.0]),
    )
    assert fitted.x.tolist() == pytest.approx([0.5, 0.7])
    assert fitted.y.tolist() == pytest.approx([0.25, 1.0])


def test_isotonic_fit_drops_zero_weight_knots() -> None:
    fitted = fit_isotonic(
        np.array([0.1, 0.5, 0.9]),
        np.array([1.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 1.0]),
    )
    assert fitted.x.tolist() == pytest.approx([0.5, 0.9])
    assert fitted.y.tolist() == pytest.approx([0.0, 1.0])


def test_isotonic_fit_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="1-D"):
        fit_isotonic(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="positive weight"):
        fit_isotonic(np.zeros(0), np.zeros(0))
    with pytest.raises(ValueError, match="positive weight"):
        fit_isotonic(np.ones(2), np.ones(2), np.zeros(2))


@settings(max_examples=40)
@given(st.lists(st.tuples(st.floats(0.0, 1.0), st.booleans()), min_size=1, max_size=40))
def test_isotonic_map_is_monotone_and_in_unit_interval(
    rows: list[tuple[float, bool]],
) -> None:
    p = np.array([row[0] for row in rows])
    y = np.array([float(row[1]) for row in rows])
    fitted = fit_isotonic(p, y)
    grid = fitted(np.linspace(0.0, 1.0, 51))
    assert np.all(np.diff(grid) >= -1e-12)
    assert np.all((grid >= 0.0) & (grid <= 1.0))
    assert np.all(np.diff(fitted.x) > 0)


def _dist(rows: list[list[float]]) -> MinutesDist:
    keys = pl.DataFrame(
        {"player_key": list(range(len(rows))), "fixture_id": [1] * len(rows)}
    )
    return MinutesDist(keys, MINUTE_BINS, np.asarray(rows, dtype=np.float64))


def test_recalibrate_rescales_groups_and_keeps_shapes() -> None:
    # bins 0, 15, 30, 45, 60, 75, 90
    dist = _dist([[0.5, 0.1, 0.1, 0.0, 0.0, 0.1, 0.2]])
    calibration = MinutesCalibration(
        played=fit_isotonic(np.array([0.0, 1.0]), np.array([0.2, 1.0])),
        long=None,
        n_rows=2,
    )
    out = recalibrate_minutes(dist, calibration)
    played, long = played_and_long(out)
    # played 0.5 → 0.2 + 0.8·0.5 = 0.6; 60+ mass kept at 0.3.
    assert played[0] == pytest.approx(0.6)
    assert long[0] == pytest.approx(0.3)
    assert out.pmf[0, 1] == pytest.approx(out.pmf[0, 2])
    assert out.pmf[0, 6] == pytest.approx(2 * out.pmf[0, 5])
    assert out.pmf.sum() == pytest.approx(1.0)


def test_recalibrate_fallback_shapes_and_hard_zero() -> None:
    dist = _dist(
        [
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],  # no cameo mass yet
            [0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0],  # no 60+ mass yet
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # gated out: stays 0
        ]
    )
    calibration = MinutesCalibration(
        played=fit_isotonic(np.array([0.0, 1.0]), np.array([0.3, 0.9])),
        long=fit_isotonic(np.array([0.0, 0.5]), np.array([0.1, 0.4])),
        n_rows=2,
    )
    out = recalibrate_minutes(dist, calibration)
    played, long = played_and_long(out)
    assert out.pmf[0, 1] > 0.0  # cameo mass borrowed the 15-minute shape
    assert out.pmf[1, 6] > 0.0  # 60+ mass borrowed the 90-minute shape
    assert played[2] == 0.0
    assert long[2] == 0.0
    assert np.all(long <= played + 1e-12)
    assert np.allclose(out.pmf.sum(axis=1), 1.0)


def test_recalibrate_identity_and_empty_are_passthrough() -> None:
    dist = _dist([[0.5, 0.1, 0.1, 0.0, 0.0, 0.1, 0.2]])
    assert recalibrate_minutes(dist, MinutesCalibration.identity()) is dist
    empty = MinutesDist(
        pl.DataFrame(schema={"player_key": pl.Int64(), "fixture_id": pl.Int64()}),
        MINUTE_BINS,
        np.zeros((0, len(MINUTE_BINS))),
    )
    cal = MinutesCalibration(
        played=fit_isotonic(np.array([0.5]), np.array([1.0])), long=None, n_rows=1
    )
    assert recalibrate_minutes(empty, cal) is empty


def test_calibration_deadlines_pick_prior_seasons_only(tmp_path: Path) -> None:
    store = _store(tmp_path, seasons=("2022-23", "2023-24", "2024-25"))
    view = PITData(store).view(GWKey("2024-25", 3))
    one = calibration_deadlines(view, 1, 2)
    assert [key for key, _ in one] == [
        GWKey("2023-24", 2),
        GWKey("2023-24", 4),
        GWKey("2023-24", 6),
    ]
    assert all(deadline <= view.cutoff for _, deadline in one)
    two = calibration_deadlines(view, 2, 3)
    assert [key for key, _ in two] == [
        GWKey("2022-23", 3),
        GWKey("2022-23", 6),
        GWKey("2023-24", 3),
        GWKey("2023-24", 6),
    ]
    first = PITData(store).view(GWKey("2022-23", 3))
    assert calibration_deadlines(first, 1, 2) == []


def test_wrapper_learns_prior_season_rates_out_of_sample(tmp_path: Path) -> None:
    store = _store(tmp_path)
    view = PITData(store).view(GWKey("2024-25", 3))
    model = IsotonicMinutes(_spec())
    model.fit(view)
    # One fit on the current view, then one per calibration deadline.
    expected = [_deadline("2023-24", gw) for gw in (2, 4, 6)]
    assert _ConstMinutes.fits == [view.cutoff, *expected]
    assert model.calibration.n_rows == 3 * _PLAYERS
    keys = pl.DataFrame({"player_key": [1, 99], "fixture_id": [301, 301]})
    played, long = played_and_long(model.predict(view, keys))
    # 8 of 10 played and 3 of 10 went 60+ in 2023-24.
    assert played[0] == pytest.approx(0.8)
    assert long[0] == pytest.approx(0.3)
    assert played[1] == 0.0


def test_wrapper_caches_calibration_and_refits_base(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pit = PITData(store)
    model = IsotonicMinutes(_spec())
    model.fit(pit.view(GWKey("2024-25", 3)))
    first = len(_ConstMinutes.fits)
    again = IsotonicMinutes(_spec())
    again.fit(pit.view(GWKey("2024-25", 4)).within_seasons({"2023-24", "2024-25"}))
    # Different source window → recomputed; same window again → cached.
    second = len(_ConstMinutes.fits)
    assert second == first + 4
    again.fit(pit.view(GWKey("2024-25", 5)).within_seasons({"2023-24", "2024-25"}))
    assert len(_ConstMinutes.fits) == second + 1
    assert again.calibration.n_rows == 3 * _PLAYERS


def test_wrapper_is_identity_without_enough_rows(tmp_path: Path) -> None:
    store = _store(tmp_path)
    view = PITData(store).view(GWKey("2024-25", 3))
    thin = IsotonicMinutes(_spec(min_count=500))
    thin.fit(view)
    assert thin.calibration == MinutesCalibration.identity()
    off = IsotonicMinutes(_spec(calibrate_played=False, calibrate_60=False))
    off.fit(view)
    assert off.calibration == MinutesCalibration.identity()
    keys = pl.DataFrame({"player_key": [1], "fixture_id": [301]})
    played, _ = played_and_long(thin.predict(view, keys))
    assert played[0] == pytest.approx(0.5)


def test_wrapper_single_probability_and_no_labels(tmp_path: Path) -> None:
    store = _store(tmp_path)
    view = PITData(store).view(GWKey("2024-25", 3))
    only_played = IsotonicMinutes(_spec(calibrate_60=False))
    only_played.fit(view)
    assert only_played.calibration.long is None
    assert only_played.calibration.played is not None
    # Prior-season deadlines without stats rows → no pairs → identity.
    empty = DataStore(tmp_path / "bare")
    empty.write("gameweeks", store.read("gameweeks"))
    bare = IsotonicMinutes(_spec())
    bare.fit(PITData(empty).view(GWKey("2024-25", 3)))
    assert bare.calibration == MinutesCalibration.identity()
    # Stats only for prior GW 2: deadlines 4 and 6 have nothing to predict.
    sparse = DataStore(tmp_path / "sparse")
    sparse.write("gameweeks", store.read("gameweeks"))
    sparse.write(
        "player_fixture_stats",
        store.read("player_fixture_stats").filter(
            (pl.col("season") == "2024-25") | (pl.col("gw") == 2)
        ),
    )
    partial = IsotonicMinutes(_spec(min_count=5))
    partial.fit(PITData(sparse).view(GWKey("2024-25", 3)))
    assert partial.calibration.n_rows == _PLAYERS


def test_wrapper_errors() -> None:
    with pytest.raises(ValueError, match="components.base"):
        IsotonicMinutes(ModelSpec(name="x", kind="isotonic_minutes"))
    with pytest.raises(ValueError, match="calibration_every"):
        IsotonicMinutes(_spec(calibration_every=0))
    model = IsotonicMinutes(_spec())
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(
            None,  # type: ignore[arg-type]
            pl.DataFrame({"player_key": [1], "fixture_id": [1]}),
        )


def test_isotonic_specs_load_and_register() -> None:
    specs = load_model_specs()
    assert get_component("isotonic_minutes") is IsotonicMinutes
    component = specs["isotonic_minutes_v1"]
    assert component.components["base"].kind == "empirical_minutes_v2"
    fork = specs["dc_layered_minutes_isotonic_v1"]
    # Until the composites declare data_sources (F1 step 28), compare
    # the standalone spec without its declarations.
    assert fork.components["minutes"] == _undeclared(component)
    production = specs["dc_layered_v4"]
    assert fork.components["minutes"].components["base"].params == (
        production.components["minutes"].params
    )
    for slot in ("score", "involvement", "other"):
        assert fork.components[slot] == production.components[slot]
    assert fork.params == production.params


def test_real_base_calibrates_and_ignores_rows_after_the_cutoff(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    spec = ModelSpec(
        name="isotonic_real",
        kind="isotonic_minutes",
        params={"calibration_every": 2, "min_count": 20},
        components={
            "base": ModelSpec(
                name="empirical_minutes_v2",
                kind="empirical_minutes_v2",
                params={"soft_squad": False, "calibrate_chance_flags": False},
            )
        },
    )
    keys = pl.DataFrame({"player_key": [1, 4, 7], "fixture_id": [301] * 3})
    view = PITData(store).view(GWKey("2024-25", 3))
    model = IsotonicMinutes(spec)
    model.fit(view)
    assert model.calibration.n_rows == 3 * _PLAYERS
    before = model.predict(view, keys).pmf
    # A late correction to a prior-season row and a future result, both
    # stamped after the cutoff, must not change anything.
    late = view.cutoff + timedelta(days=30)
    stats = store.read("player_fixture_stats")
    leak = stats.filter(
        (pl.col("season") == "2023-24") & (pl.col("gw") == 2)
    ).with_columns(
        pl.lit(90, dtype=pl.Int32).alias("minutes"), pl.lit(late).alias("available_at")
    )
    future = stats.filter(
        (pl.col("season") == "2024-25") & (pl.col("gw") == 6)
    ).with_columns(pl.lit(late).alias("available_at"))
    store.write("player_fixture_stats", leak)
    store.write("player_fixture_stats", future)
    clear_calibration_cache()
    again = IsotonicMinutes(spec)
    rerun = PITData(store).view(GWKey("2024-25", 3))
    again.fit(rerun)
    after = again.predict(rerun, keys).pmf
    assert np.allclose(before, after)

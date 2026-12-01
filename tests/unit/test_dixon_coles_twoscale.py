"""Two-timescale Dixon-Coles: scalars from a long window, teams from a short one."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import fplt.models.components.score  # noqa: F401 — registers the components
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.component_params import (
    DixonColesTwoScaleParams,
    parse_component_params,
    resolve_component_params,
)
from fplt.models.components.score.dixon_coles import MatchScoreModel
from fplt.models.components.score.dixon_coles_twoscale import TwoScaleMatchScoreModel
from fplt.models.spec import ModelSpec, get_component
from fplt.store.fingerprint import required_tables
from fplt.types import GWKey

_SEASON = "2024-25"
_PRIOR = "2023-24"
_START = datetime(2024, 8, 1, tzinfo=UTC)
_BASE: dict[str, Any] = {
    "home_advantage": 1.3,
    "rho": -0.1,
    "fit_rho": True,
    "fit_home_advantage": True,
    "new_team_prior_strength": 3.0,
    "promoted_prior_strength": 8.0,
}


def _spec(kind: str, **params: Any) -> ModelSpec:
    return ModelSpec(name="t", kind=kind, params={**_BASE, **params})


def _utc(frame: pl.DataFrame) -> pl.DataFrame:
    columns = [
        pl.col(name).cast(pl.Datetime("us", "UTC"))
        for name, dtype in frame.schema.items()
        if isinstance(dtype, pl.Datetime)
    ]
    return frame.with_columns(columns) if columns else frame


def _write_league(
    store: DataStore,
    rows: list[tuple[str, int, int, int, int, datetime, tuple[int | None, int | None]]],
) -> DataStore:
    """Write fixtures (season, gw, fixture_id, home, away, kickoff, score)."""
    gws = sorted({(r[0], r[1]) for r in rows})
    deadlines = {
        key: min(r[5] for r in rows if (r[0], r[1]) == key) - timedelta(hours=21)
        for key in gws
    }
    done = {key: all(r[6][0] is not None for r in rows if r[:2] == key) for key in gws}
    store.write(
        "gameweeks",
        _utc(
            pl.DataFrame(
                {
                    "season": [k[0] for k in gws],
                    "gw": [k[1] for k in gws],
                    "deadline_time": [deadlines[k] for k in gws],
                    "finished": [done[k] for k in gws],
                    "data_checked": [done[k] for k in gws],
                    "available_at": [_START - timedelta(days=400)] * len(gws),
                    "source": ["fpl_api"] * len(gws),
                }
            )
        ),
    )
    store.write(
        "fixtures",
        _utc(
            pl.DataFrame(
                {
                    "season": [r[0] for r in rows],
                    "fixture_id": [r[2] for r in rows],
                    "gw": [r[1] for r in rows],
                    "team_h_key": [r[3] for r in rows],
                    "team_a_key": [r[4] for r in rows],
                    "kickoff_time": [r[5] for r in rows],
                    "team_h_score": [r[6][0] for r in rows],
                    "team_a_score": [r[6][1] for r in rows],
                    "finished": [r[6][0] is not None for r in rows],
                    "available_at": [
                        r[5] + timedelta(hours=3)
                        if r[6][0] is not None
                        else deadlines[(r[0], r[1])] - timedelta(days=1)
                        for r in rows
                    ],
                    "source": ["fpl_api"] * len(rows),
                }
            )
        ),
    )
    return store


def _two_regime_league(store: DataStore, n_gw: int = 38) -> DataStore:
    """Early weeks: big home edge and low-score clustering; late weeks: neither."""
    rng = np.random.default_rng(7)
    rows = []
    fid = 0
    for gw in range(1, n_gw + 1):
        early = gw <= n_gw // 2
        for home, away in (
            ((1, 2), (3, 4), (2, 3), (4, 1))
            if gw % 2
            else (
                (2, 1),
                (4, 3),
                (3, 2),
                (1, 4),
            )
        ):
            fid += 1
            base = 1.0
            lam_h = base * (1.9 if early else 1.0) * (1.4 if home == 1 else 1.0)
            lam_a = base * (1.4 if away == 1 else 1.0)
            score: tuple[int | None, int | None] = (
                int(rng.poisson(lam_h)),
                int(rng.poisson(lam_a)),
            )
            if gw == n_gw:
                score = (None, None)
            kick = _START + timedelta(days=7 * gw, hours=fid % 3)
            rows.append((_SEASON, gw, fid, home, away, kick, score))
    return _write_league(store, rows)


@pytest.fixture(scope="module")
def league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    return _two_regime_league(DataStore(tmp_path_factory.mktemp("twoscale")))


_AS_OF = GWKey(_SEASON, 38)


def _fit(store: DataStore, model: MatchScoreModel, as_of: GWKey = _AS_OF) -> None:
    model.fit(PITData(store).view(as_of))


def _ratings(model: MatchScoreModel) -> np.ndarray:
    return np.array(
        [model._attack[t] for t in model._teams]
        + [model._defence[t] for t in model._teams]
    )


def test_kind_is_registered_and_distinct() -> None:
    assert get_component("dixon_coles_twoscale") is TwoScaleMatchScoreModel
    assert get_component("dixon_coles") is MatchScoreModel


def test_equal_scales_without_long_prior_reproduce_single_scale(
    league: DataStore,
) -> None:
    single = MatchScoreModel(_spec("dixon_coles", xi=0.01))
    two = TwoScaleMatchScoreModel(
        _spec(
            "dixon_coles_twoscale",
            xi_team=0.01,
            xi_global=0.01,
            long_prior_strength=0.0,
        )
    )
    _fit(league, single)
    _fit(league, two)
    assert two._home == pytest.approx(single._home, rel=1e-6)
    assert two._rho == pytest.approx(single._rho, abs=1e-6)
    np.testing.assert_allclose(_ratings(two), _ratings(single), rtol=2e-3)


def test_scalars_come_from_the_long_window(league: DataStore) -> None:
    short = MatchScoreModel(_spec("dixon_coles", xi=0.05))
    long_ = MatchScoreModel(_spec("dixon_coles", xi=0.0))
    two = TwoScaleMatchScoreModel(
        _spec("dixon_coles_twoscale", xi_team=0.05, xi_global=0.0)
    )
    for model in (short, long_, two):
        _fit(league, model)
    # The two regimes disagree, so a short window reads a different HA.
    assert abs(short._home - long_._home) > 0.05
    assert two._home == pytest.approx(long_._home, rel=1e-6)
    assert two._rho == pytest.approx(long_._rho, abs=1e-6)


def test_team_ratings_shrink_toward_long_ratings(league: DataStore) -> None:
    long_ = MatchScoreModel(_spec("dixon_coles", xi=0.0))
    _fit(league, long_)
    distance = {}
    for strength in (0.0, 5.0, 500.0):
        two = TwoScaleMatchScoreModel(
            _spec(
                "dixon_coles_twoscale",
                xi_team=0.1,
                xi_global=0.0,
                long_prior_strength=strength,
                new_team_prior_strength=0.0,
                promoted_prior_strength=0.0,
            )
        )
        _fit(league, two)
        distance[strength] = float(np.abs(_ratings(two) - _ratings(long_)).sum())
    assert distance[500.0] < distance[5.0] < distance[0.0]
    assert distance[500.0] < 0.05


def test_empty_history_predicts_neutral(league: DataStore) -> None:
    model = TwoScaleMatchScoreModel(
        _spec("dixon_coles_twoscale", xi_team=0.01, xi_global=0.001)
    )
    view = PITData(league).view(GWKey(_SEASON, 1))
    model.fit(view)
    assert model._teams == []
    dist = model.predict(
        view, pl.DataFrame({"fixture_id": [1], "team_h_key": [1], "team_a_key": [2]})
    )
    assert dist.pmf.sum() == pytest.approx(1.0)


def test_single_match_two_teams_is_finite(tmp_path: Path) -> None:
    kick = _START + timedelta(days=7)
    store = _write_league(
        DataStore(tmp_path),
        [
            (_SEASON, 1, 1, 1, 2, kick, (2, 0)),
            (_SEASON, 2, 2, 2, 1, kick + timedelta(days=7), (None, None)),
        ],
    )
    model = TwoScaleMatchScoreModel(
        _spec("dixon_coles_twoscale", xi_team=0.02, xi_global=0.002)
    )
    _fit(store, model, GWKey(_SEASON, 2))
    assert model._teams == [1, 2]
    assert np.all(np.isfinite(_ratings(model)))
    assert np.mean([model._attack[t] for t in (1, 2)]) == pytest.approx(1.0, rel=0.5)


def test_promoted_team_is_shrunk_harder(tmp_path: Path) -> None:
    rows = [
        (_PRIOR, 1, 1, 1, 2, datetime(2023, 9, 1, tzinfo=UTC), (1, 0)),
        (_PRIOR, 2, 2, 2, 1, datetime(2023, 9, 8, tzinfo=UTC), (0, 1)),
        (_SEASON, 1, 3, 3, 1, _START + timedelta(days=7), (4, 0)),
        (_SEASON, 1, 4, 2, 3, _START + timedelta(days=7), (0, 3)),
        (_SEASON, 2, 5, 1, 2, _START + timedelta(days=14), (None, None)),
    ]
    store = _write_league(DataStore(tmp_path), rows)
    attack = {}
    for promoted in (0.0, 20.0):
        model = TwoScaleMatchScoreModel(
            _spec(
                "dixon_coles_twoscale",
                xi_team=0.02,
                xi_global=0.0,
                promoted_prior_strength=promoted,
            )
        )
        _fit(store, model, GWKey(_SEASON, 2))
        attack[promoted] = model._attack[3]
    assert abs(attack[20.0] - 1.0) < abs(attack[0.0] - 1.0)


def test_form_multipliers_are_built_when_enabled(league: DataStore) -> None:
    model = TwoScaleMatchScoreModel(
        _spec(
            "dixon_coles_twoscale",
            xi_team=0.02,
            xi_global=0.0,
            form_window=3,
            form_strength=0.5,
        )
    )
    _fit(league, model)
    assert model._attack_form
    assert set(model._attack_form) <= set(model._teams)


def test_fixed_scalars_stay_at_spec_values(league: DataStore) -> None:
    model = TwoScaleMatchScoreModel(
        ModelSpec(
            name="t",
            kind="dixon_coles_twoscale",
            params={"home_advantage": 1.25, "rho": -0.07, "xi_team": 0.02},
        )
    )
    _fit(league, model)
    assert model._home == 1.25
    assert model._rho == -0.07


@pytest.mark.parametrize(
    "bad",
    [
        {"xi_team": -0.1},
        {"xi_global": -0.1},
        {"long_prior_strength": -1.0},
        {"xi": 0.0065},
        {"market_prior_source": "history"},
        {"not_a_param": 1},
        {"xi_team": "fast"},
    ],
)
def test_params_validation_rejects(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="validation error|not used|unsupported"):
        parse_component_params(DixonColesTwoScaleParams, bad)
    with pytest.raises(ValueError, match="validation error|not used|unsupported"):
        TwoScaleMatchScoreModel(_spec("dixon_coles_twoscale", **bad))


def test_params_defaults_and_resolution() -> None:
    resolved = resolve_component_params("dixon_coles_twoscale", {"xi_team": 0.01})
    assert resolved["xi_team"] == 0.01
    assert resolved["xi_global"] == 0.0
    assert resolved["long_prior_strength"] == 3.0
    assert resolved["use_closing_proxy"] is False
    # The production kind does not grow the new keys (spec hashes stay put).
    assert "xi_team" not in resolve_component_params("dixon_coles", {})


def test_fingerprint_reads_fixture_tables() -> None:
    spec = ModelSpec(name="s", kind="dixon_coles_twoscale", params={})
    assert {"fixtures", "teams", "match_odds"} <= required_tables(spec)


@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    xi_team=st.floats(0.0, 0.2),
    xi_global=st.floats(0.0, 0.02),
    strength=st.floats(0.0, 50.0),
)
def test_predicted_scoreline_rows_sum_to_one(
    league: DataStore, xi_team: float, xi_global: float, strength: float
) -> None:
    model = TwoScaleMatchScoreModel(
        _spec(
            "dixon_coles_twoscale",
            xi_team=xi_team,
            xi_global=xi_global,
            long_prior_strength=strength,
        )
    )
    view = PITData(league).view(_AS_OF)
    model.fit(view)
    fixtures = pl.DataFrame(
        {"fixture_id": [1, 2], "team_h_key": [1, 3], "team_a_key": [2, 4]}
    )
    dist = model.predict(view, fixtures)
    np.testing.assert_allclose(dist.pmf.sum(axis=(1, 2)), 1.0, atol=1e-9)

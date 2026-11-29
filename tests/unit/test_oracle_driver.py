"""Oracle-gain driver over stored component tables (#487)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
import pytest

from fplt.backtest.oracle_driver import (
    minutes_samples,
    oracle_attribution,
    scoreline_samples,
    stored_draws,
)
from fplt.schemas.error_attribution import ErrorAttributionSchema
from fplt.schemas.run_components import (
    COMPONENT_INVOLVEMENT_COLUMNS,
    COMPONENT_MINUTES_COLUMNS,
    COMPONENT_SCORELINE_COLUMNS,
)
from fplt.types import GWKey

_DL = datetime(2024, 8, 16, 17, tzinfo=UTC)
# (player_key, team_key, position, xmins, p_played, p_60, real_minutes, pts, goals)
_PLAYERS = [
    (1, 10, "MID", 80.0, 0.95, 0.85, 90, 8, 1),
    (2, 10, "DEF", 85.0, 0.95, 0.9, 90, 6, 0),
    (3, 20, "FWD", 70.0, 0.9, 0.7, 0, 0, 0),
    (4, 20, "GK", 90.0, 1.0, 1.0, 90, 2, 0),
]
_REAL_MINUTES = {p[0]: p[6] for p in _PLAYERS}


def _keys(fixture_id: int, gw: int) -> dict[str, object]:
    return {
        "run_id": "r1",
        "as_of_season": "2024-25",
        "as_of_gw": gw,
        "deadline_utc": _DL,
        "target_season": "2024-25",
        "target_gw": gw,
        "horizon": 1,
        "fixture_id": fixture_id,
        "schema_version": 1,
    }


def _tables(gws: tuple[int, ...] = (1,)) -> dict[str, Any]:
    mins: list[dict[str, Any]] = []
    inv: list[dict[str, Any]] = []
    score: list[dict[str, Any]] = []
    outc: list[dict[str, Any]] = []
    res: list[dict[str, Any]] = []
    for gw in gws:
        fid = 100 + gw
        for pk, tk, pos, xm, pp, p60, rm, pts, g in _PLAYERS:
            base = {**_keys(fid, gw), "player_key": pk, "team_key": tk}
            mins.append({**base, "xmins": xm, "p_played": pp, "p_60": p60})
            inv.append(
                {
                    **base,
                    "goal_weight": 0.5,
                    "assist_weight": 0.5,
                    "exp_goals": 0.5,
                    "exp_assists": 0.5,
                    "exp_goals_method": "sim_mean",
                }
            )
            outc.append(
                {
                    "season": "2024-25",
                    "gw": gw,
                    "fixture_id": fid,
                    "player_key": pk,
                    "team_key": tk,
                    "position": pos,
                    "price_band": "mid",
                    "pts": pts,
                    "minutes": rm,
                    "goals": g,
                    "assists": 0,
                }
            )
        for tk, opp, home, eg, oeg in (
            (10, 20, True, 1.6, 1.0),
            (20, 10, False, 1.0, 1.6),
        ):
            score.append(
                {
                    **_keys(fid, gw),
                    "team_key": tk,
                    "opponent_team_key": opp,
                    "is_home": home,
                    "team_eg": eg,
                    "opp_eg": oeg,
                    "p_cs": 0.25,
                }
            )
        res.append(
            {
                "season": "2024-25",
                "fixture_id": fid,
                "team_h_key": 10,
                "team_a_key": 20,
                "team_h_score": 1,
                "team_a_score": 0,
            }
        )
    return {
        "minutes": pl.DataFrame(mins, schema=COMPONENT_MINUTES_COLUMNS),
        "involvement": pl.DataFrame(inv, schema=COMPONENT_INVOLVEMENT_COLUMNS),
        "scoreline": pl.DataFrame(score, schema=COMPONENT_SCORELINE_COLUMNS),
        "outcomes": pl.DataFrame(outc),
        "results": pl.DataFrame(res),
    }


def _run(tables: dict[str, Any], **kwargs: Any) -> pl.DataFrame:
    params: dict[str, Any] = {"model_id": "m", "n_sims": 200, "bootstrap_reps": 20}
    return oracle_attribution(**{**tables, **params, **kwargs})


def test_minutes_samples_support_and_mean() -> None:
    rng = np.random.default_rng(0)
    xm, pp, p60 = np.array([80.0, 0.0]), np.array([0.95, 0.0]), np.array([0.85, 0.0])
    draws = minutes_samples(xm, pp, p60, 20000, rng)
    assert draws.shape == (2, 20000)
    assert set(np.unique(draws).tolist()) <= {0, 30, *range(60, 91)}
    assert draws[1].max() == 0
    assert abs(draws[0].mean() - 80.0) < 1.5
    assert abs((draws[0] > 0).mean() - 0.95) < 0.01


def test_scoreline_samples_means() -> None:
    draws = scoreline_samples(1.6, 0.8, 20000, np.random.default_rng(1))
    assert draws.shape == (20000, 2)
    assert abs(draws[:, 0].mean() - 1.6) < 0.05
    assert abs(draws[:, 1].mean() - 0.8) < 0.05


def test_attribution_valid_and_deterministic() -> None:
    tables = _tables((1, 2, 3))
    first = _run(tables)
    second = _run(tables)
    keys = ["season", "position", "price_band", "component", "metric"]
    assert first.sort(keys).equals(second.sort(keys))
    ErrorAttributionSchema.validate(first)
    assert set(first["component"].unique().to_list()) == {
        "minutes",
        "scoreline",
        "involvement",
    }
    assert set(first["metric"].unique().to_list()) == {"rps", "log_score", "mse_mean"}
    assert first["n"].unique().to_list() == [3]  # one player per position x 3 GWs


def test_per_gw_rows_and_component_subset() -> None:
    out = _run(_tables((1, 2)), per_gw=True, components=("minutes",))
    assert out["component"].unique().to_list() == ["minutes"]
    assert set(out["gw"].drop_nulls().unique().to_list()) == {1, 2}


def test_empty_or_unresolved_history_returns_empty_valid_frame() -> None:
    tables = _tables()
    empty = _run({**tables, "minutes": tables["minutes"].clear()})
    assert empty.is_empty()
    ErrorAttributionSchema.validate(empty)
    assert _run({**tables, "results": tables["results"].clear()}).is_empty()


def test_fixture_skipped_without_two_scoreline_sides_or_players() -> None:
    tables = _tables()
    assert _run({**tables, "scoreline": tables["scoreline"].head(1)}).is_empty()
    assert _run({**tables, "involvement": tables["involvement"].clear()}).is_empty()


def test_horizon_filter_excludes_other_horizons() -> None:
    tables = _tables()
    shifted = tables["minutes"].with_columns(pl.lit(3).alias("horizon"))
    assert _run({**tables, "minutes": shifted}).is_empty()


def test_involvement_oracle_changes_with_realised_weights() -> None:
    tables = _tables((1, 2))
    out = _run(tables, components=("involvement",))
    ErrorAttributionSchema.validate(out)
    assert out["component"].unique().to_list() == ["involvement"]
    # stored weights are 0.5 for everyone; realised goals sit with one player
    assert float(np.abs(out["gain"].to_numpy()).max()) > 0.0


def test_unsupported_component_raises() -> None:
    with pytest.raises(ValueError, match="unsupported oracle components"):
        _run(_tables(), components=("other",))


@pytest.mark.slow
def test_perfect_minutes_forecast_gives_zero_minutes_gain() -> None:
    tables = _tables((1, 2))
    real = pl.col("player_key").replace_strict(_REAL_MINUTES, return_dtype=pl.Float64)
    perfect = tables["minutes"].with_columns(
        real.alias("xmins"),
        (real > 0).cast(pl.Float64).alias("p_played"),
        (real >= 60).cast(pl.Float64).alias("p_60"),
    )
    out = _run({**tables, "minutes": perfect}, components=("minutes",))
    assert float(np.abs(out["gain"].to_numpy()).max()) < 1e-9


def _pmfs(fixture_id: int, gw: int, minutes: dict[int, int]) -> dict[str, pl.DataFrame]:
    keys = {k: v for k, v in _keys(fixture_id, gw).items() if k != "run_id"}
    keys["run_id"] = "r1"
    score = pl.DataFrame(
        [{**keys, "home_goals": 1, "away_goals": 0, "probability": 1.0}]
    )
    mins = pl.DataFrame(
        [
            {
                **keys,
                "player_key": pk,
                "team_key": 0,
                "minutes_bin": m,
                "probability": 1.0,
            }
            for pk, m in minutes.items()
        ]
    )
    return {"scoreline_pmf": score, "minutes_pmf": mins}


def test_stored_draws_follow_the_stored_pmfs() -> None:
    pmfs = _pmfs(101, 1, {1: 90, 2: 60})
    out = stored_draws(
        **pmfs,
        as_of=GWKey("2024-25", 1),
        fixture_id=101,
        player_keys=np.array([2, 1]),
        n=50,
        rng=np.random.default_rng(0),
    )
    assert out is not None
    scores, mins = out
    assert (scores == [1, 0]).all()
    assert (mins[0] == 60).all()
    assert (mins[1] == 90).all()


def test_stored_draws_fall_back_when_incomplete() -> None:
    pmfs = _pmfs(101, 1, {1: 90})
    base = {"as_of": GWKey("2024-25", 1), "n": 5, "rng": np.random.default_rng(0)}
    assert (
        stored_draws(
            scoreline_pmf=None,
            minutes_pmf=pmfs["minutes_pmf"],
            fixture_id=101,
            player_keys=np.array([1]),
            **base,
        )
        is None
    )
    # Other fixture / other GW: no rows.
    assert (
        stored_draws(**pmfs, fixture_id=999, player_keys=np.array([1]), **base) is None
    )
    # A player without a stored minutes PMF forces the reconstruction.
    assert (
        stored_draws(**pmfs, fixture_id=101, player_keys=np.array([1, 2]), **base)
        is None
    )


@pytest.mark.slow
def test_stored_pmfs_replace_reconstruction() -> None:
    tables = _tables((1, 2))
    # GW1 stored (exact realised scoreline and minutes), GW2 falls back.
    pmfs = _pmfs(101, 1, _REAL_MINUTES)
    stored = _run(tables, components=("minutes", "scoreline"), **pmfs)
    fallback = _run(tables, components=("minutes", "scoreline"))
    ErrorAttributionSchema.validate(stored)
    assert stored.height == fallback.height
    assert not np.allclose(stored["gain"].to_numpy(), fallback["gain"].to_numpy())
    # Perfect stored forecast on the only stored fixture: zero gains there.
    only = _run(
        {
            k: (
                v.filter(pl.col("fixture_id") == 101)
                if "fixture_id" in v.columns
                else v
            )
            for k, v in tables.items()
        },
        components=("minutes", "scoreline"),
        **pmfs,
    )
    assert float(np.abs(only["gain"].to_numpy()).max()) < 1e-9

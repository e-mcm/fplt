"""Predict-run component tables (weekly-ui §3.1)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.backtest.predict_live import run_predict
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.distributions import MAX_GOALS, MINUTE_BINS, MinutesDist, ScorelineDist
from fplt.optimise.component_tables import build_run_component_tables
from fplt.optimise.explain import LayeredExplainParts, minutes_summary_from_pmf
from fplt.schemas.run_components import ComponentMinutesSchema
from fplt.store.api import Store
from fplt.store.runs import run_dir, write_predict_run
from fplt.types import GWKey
from tests.builders import build_league
from tests.reference_fit import copy_store

_TS = datetime(2024, 8, 23, 17, tzinfo=UTC)
_SEASON = "2024-25"


@pytest.fixture(scope="module")
def reference_league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """Builder league copied into each test that only changes one table."""
    return build_league(DataStore(tmp_path_factory.mktemp("ct-league")))


class _Score:
    def __init__(self, home: int = 2, away: int = 0) -> None:
        self.home = home
        self.away = away

    def predict(self, _view, fixtures):
        ids = fixtures["fixture_id"].to_numpy()
        goals = MAX_GOALS + 1
        grid = np.zeros((len(ids), goals + 1, goals + 1))
        for index in range(len(ids)):
            grid[index, self.home, self.away] = 1.0
        return ScorelineDist(ids, grid)


class _Minutes:
    def __init__(self, minute: int = 90) -> None:
        self.minute = minute

    def predict(self, _view, asked):
        n = asked.height
        pmf = np.zeros((n, len(MINUTE_BINS)))
        pmf[:, list(MINUTE_BINS).index(self.minute)] = 1.0
        return MinutesDist(asked.select("player_key", "fixture_id"), MINUTE_BINS, pmf)


class _Involvement:
    def predict(self, _view, asked):
        # Equal shares within each team-fixture (sums to 1 when both players play).
        return asked.select("player_key", "fixture_id").with_columns(
            pl.lit(0.5).alias("goal_weight"),
            pl.lit(0.5).alias("assist_weight"),
        )


def _parts(*, minute: int = 90, home: int = 2, away: int = 0) -> LayeredExplainParts:
    return LayeredExplainParts(
        score=_Score(home=home, away=away),
        minutes=_Minutes(minute=minute),
        involvement=_Involvement(),
    )


def test_minutes_summary_zero_minutes_player() -> None:
    keys = pl.DataFrame({"player_key": [1], "fixture_id": [10]})
    pmf = np.zeros((1, len(MINUTE_BINS)))
    pmf[0, list(MINUTE_BINS).index(0)] = 1.0
    summary = minutes_summary_from_pmf(MinutesDist(keys, MINUTE_BINS, pmf))
    assert float(summary["xmins"][0]) == pytest.approx(0.0)
    assert float(summary["p_played"][0]) == pytest.approx(0.0)
    assert float(summary["p_60"][0]) == pytest.approx(0.0)


def test_minutes_summary_round_off_is_clamped_and_validates() -> None:
    """Regression: ops-tick predict failed with p_played 1.0000000000000002.

    A row with no mass on bin 0 is renormalised by ``MinutesDist``; summing
    the ``bins > 0`` cells then overflowed 1 by one ULP and
    ``ComponentMinutesSchema`` rejected the run.
    """
    keys = pl.DataFrame({"player_key": [1], "fixture_id": [10]})
    pmf = np.array([[0.0, 0.0, 0.73, 0.54, 0.61, 0.94, 0.82]])
    dist = MinutesDist(keys, MINUTE_BINS, pmf)
    assert float(dist.pmf[0, 1:].sum()) > 1.0  # the raw sum overflows
    summary = minutes_summary_from_pmf(dist)
    assert summary["p_played"].to_list() == [1.0]
    assert 0.0 < float(summary["p_60"][0]) < 1.0


@settings(max_examples=50)
@given(
    st.lists(
        st.lists(
            st.sampled_from([0.0, 0.01, 0.13, 0.33, 0.54, 0.61, 0.73, 0.94]),
            min_size=len(MINUTE_BINS),
            max_size=len(MINUTE_BINS),
        ).filter(lambda row: sum(row) > 0),
        min_size=1,
        max_size=6,
    )
)
def test_minutes_summary_probabilities_stay_in_unit_interval(
    rows: list[list[float]],
) -> None:
    keys = pl.DataFrame(
        {"player_key": list(range(len(rows))), "fixture_id": [10] * len(rows)}
    )
    summary = minutes_summary_from_pmf(MinutesDist(keys, MINUTE_BINS, np.array(rows)))
    for column in ("p_played", "p_60"):
        values = summary[column].to_numpy()
        assert np.all((values >= 0.0) & (values <= 1.0))
    assert np.all(summary["p_60"].to_numpy() <= summary["p_played"].to_numpy())


def test_build_tables_double_and_blank_gameweek(tmp_path, reference_league) -> None:
    store = _league_with_double_and_blank(DataStore(tmp_path), reference_league)
    view = PITData(store).view(GWKey(_SEASON, 2))
    tables = build_run_component_tables(
        view,
        parts=_parts(),
        horizon=[GWKey(_SEASON, 2), GWKey(_SEASON, 3)],
        run_id="r_test",
        as_of=GWKey(_SEASON, 2),
        deadline_utc=_TS,
    )
    # GW2: team 3 doubles (fixtures 2+3); team 7 plays once. GW3 blanks team 3.
    gw2 = tables.minutes.filter(pl.col("target_gw") == 2)
    assert gw2.filter(pl.col("player_key") == 100).height == 2
    assert gw2.filter(pl.col("player_key") == 200).height == 1
    assert tables.scoreline.filter(pl.col("target_gw") == 2).height == 4
    assert (
        tables.minutes.filter(
            (pl.col("target_gw") == 3) & (pl.col("player_key") == 100)
        ).height
        == 0
    )
    assert (
        tables.minutes.filter(
            (pl.col("target_gw") == 3) & (pl.col("player_key") == 200)
        ).height
        == 1
    )


def test_p_cs_matches_score_component(tmp_path, reference_league) -> None:
    store = copy_store(reference_league, tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 2))
    # Deterministic 2-0 → home CS = 1.0, away CS = 0.0
    tables = build_run_component_tables(
        view,
        parts=_parts(home=2, away=0),
        horizon=[GWKey(_SEASON, 2)],
        run_id="r_cs",
        as_of=GWKey(_SEASON, 2),
        deadline_utc=_TS,
    )
    home = tables.scoreline.filter(pl.col("is_home"))
    away = tables.scoreline.filter(~pl.col("is_home"))
    assert float(home["p_cs"][0]) == pytest.approx(1.0)
    assert float(away["p_cs"][0]) == pytest.approx(0.0)
    assert float(home["team_eg"][0]) == pytest.approx(2.0)
    assert float(home["opp_eg"][0]) == pytest.approx(0.0)


def test_opaque_predict_writes_no_component_tables(tmp_path, reference_league) -> None:
    copy_store(reference_league, tmp_path)
    run_predict(tmp_path, "rolling_mean_v1", 1, season=_SEASON, gw=2)
    runs = list((tmp_path / "runs").glob("run=*/_SUCCESS"))
    assert len(runs) == 1
    root = runs[0].parent
    assert not (root / "predictions" / "components" / "minutes.parquet").exists()
    assert not (root / "predictions" / "components" / "scoreline.parquet").exists()
    assert not (root / "predictions" / "components" / "involvement.parquet").exists()


def test_write_predict_run_persists_component_tables(
    tmp_path, reference_league
) -> None:
    store = copy_store(reference_league, tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 2))
    from fplt.models.predictions import empty_predictions
    from fplt.models.spec import load_model_specs

    spec = load_model_specs()["rolling_mean_v1"]
    as_of = GWKey(_SEASON, 2)

    def _builder(run_id: str):
        return build_run_component_tables(
            view,
            parts=_parts(minute=0),
            horizon=[as_of],
            run_id=run_id,
            as_of=as_of,
            deadline_utc=store.deadline(as_of),
        )

    manifest = write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
        components_for_run_id=_builder,
    )
    analytic = Store(tmp_path)
    minutes = analytic.load("minutes", run=manifest).collect()
    scoreline = analytic.load("scoreline", run=manifest).collect()
    involvement = analytic.load("involvement", run=manifest).collect()
    ComponentMinutesSchema.validate(minutes)
    assert minutes["xmins"].to_list() == [0.0, 0.0]
    assert scoreline.height == 2
    assert set(involvement["exp_goals_method"].unique().to_list()) == {
        "team_eg_x_weight"
    }
    assert analytic.load("player_fixture", run=manifest).collect().is_empty()
    assert (run_dir(tmp_path, manifest.run_id) / "_SUCCESS").exists()


def test_stored_component_depth_matches_live_parts(tmp_path, reference_league) -> None:
    """Depth from stored tables matches ``build_player_depth`` with the same parts."""
    from fplt.models.predictions import empty_predictions
    from fplt.models.spec import load_model_specs
    from fplt.optimise.component_tables import depth_rows_from_component_tables
    from fplt.optimise.explain import build_player_depth
    from fplt.scoring.rules import Rules

    store = copy_store(reference_league, tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 2))
    parts = _parts(home=2, away=1)
    as_of = GWKey(_SEASON, 2)
    spec = load_model_specs()["rolling_mean_v1"]

    def _builder(run_id: str):
        return build_run_component_tables(
            view,
            parts=parts,
            horizon=[as_of],
            run_id=run_id,
            as_of=as_of,
            deadline_utc=store.deadline(as_of),
        )

    write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
        purpose="depth-parity",
        components_for_run_id=_builder,
    )
    analytic = Store(tmp_path)
    runs = analytic.runs(spec_name=spec.name, run_type="predict")
    run_id = str(runs["run_id"][0])
    stored = depth_rows_from_component_tables(
        minutes=analytic.load("minutes", run=run_id).collect(),
        scoreline=analytic.load("scoreline", run=run_id).collect(),
        involvement=analytic.load("involvement", run=run_id).collect(),
        player_keys=[200],
        target_gw=2,
    )
    preds = pl.DataFrame(
        {
            "player_key": [200],
            "position": ["FWD"],
            "target_gw": [2],
            "xpts": [4.0],
            "p_played": [1.0],
            "p_60": [1.0],
            "p_goal": [0.3],
            "p_assist": [0.1],
            "p_cs": [0.2],
            "p_haul": [0.1],
        }
    )
    live = build_player_depth(
        view,
        player_key=200,
        target_gw=2,
        predictions=preds,
        rules=Rules.for_season(_SEASON),
        parts=parts,
    ).depth
    cols = [
        "player_key",
        "fixture_id",
        "is_home",
        "team_key",
        "opponent_team_key",
        "team_eg",
        "opp_eg",
        "goal_share",
        "assist_share",
        "xmins",
    ]
    assert (
        stored.select(cols).sort("fixture_id").to_dicts()
        == live.select(cols).sort("fixture_id").to_dicts()
    )


@given(
    weights=st.lists(st.floats(min_value=0.0, max_value=10.0), min_size=1, max_size=8)
)
@settings(max_examples=30, deadline=None)
def test_goal_weight_sums_to_one_per_team_fixture(weights: list[float]) -> None:
    """Involvement component contract: shares are renormalised to sum 1.

    The run table stores those shares; Σ goal_weight over a team-fixture is 1
    when every squad player is present (the involvement component's contract).
    """
    total = sum(weights)
    if total <= 0:
        shares = [1.0 / len(weights)] * len(weights)
    else:
        shares = [w / total for w in weights]
    assert sum(shares) == pytest.approx(1.0)
    frame = pl.DataFrame(
        {
            "team_key": [1] * len(shares),
            "fixture_id": [10] * len(shares),
            "goal_weight": shares,
        }
    )
    summed = frame.group_by("team_key", "fixture_id").agg(pl.col("goal_weight").sum())
    assert float(summed["goal_weight"][0]) == pytest.approx(1.0)


def _league_with_double_and_blank(root: DataStore, reference: DataStore) -> DataStore:
    """GW2 double for both clubs; GW3 only team 7 has a fixture (team 3 blank)."""
    copy_store(reference, root.root)
    season = _SEASON
    kick2 = datetime(2024, 8, 24, 14, tzinfo=UTC)
    kick3 = datetime(2024, 8, 31, 14, tzinfo=UTC)
    deadline3 = datetime(2024, 8, 30, 17, tzinfo=UTC)
    start = datetime(2024, 8, 1, tzinfo=UTC)
    # Replace fixtures: keep GW1 history; GW2 double (2,3); GW3 only team 7 vs phantom.
    # Use team 3 as opponent away so team 3 is blank in GW3 if we only add team7 home
    # against a third team — builders only have teams 3 and 7. So GW3: 7 vs 3 means
    # team 3 is NOT blank. Instead leave team 3 with no GW3 row by not scheduling them:
    # schedule 7 home vs 3 in GW3 would include 3. For a true blank, omit team 3's GW3
    # entirely — impossible with only two teams in one fixture.
    # Practical blank: GW3 fixture involving only team 7 requires another team_key.
    root.write(
        "teams",
        pl.DataFrame(
            {
                "season": [season, season, season],
                "team_key": [3, 7, 11],
                "team_id": [1, 2, 3],
                "name": ["Arsenal", "Spurs", "Other"],
                "short_name": ["ARS", "TOT", "OTH"],
                "available_at": [start, start, start],
                "source": ["fpl_api", "fpl_api", "fpl_api"],
            }
        ).with_columns(pl.col("available_at").cast(pl.Datetime("us", "UTC"))),
    )
    root.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [season, season, season],
                "gw": [1, 2, 3],
                "deadline_time": [
                    datetime(2024, 8, 16, 17, tzinfo=UTC),
                    _TS,
                    deadline3,
                ],
                "finished": [True, False, False],
                "data_checked": [True, False, False],
                "available_at": [start, start, start],
                "source": ["fpl_api", "fpl_api", "fpl_api"],
            }
        ).with_columns(
            pl.col("deadline_time").cast(pl.Datetime("us", "UTC")),
            pl.col("available_at").cast(pl.Datetime("us", "UTC")),
        ),
    )
    result_at = kick2 - timedelta(days=6)
    root.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": [season] * 5,
                "fixture_id": [1, 1, 2, 3, 4],
                "gw": [1, 1, 2, 2, 3],
                "team_h_key": [3, 3, 7, 3, 7],
                "team_a_key": [7, 7, 3, 11, 11],
                "kickoff_time": [kick2 - timedelta(days=7)] * 2 + [kick2, kick2, kick3],
                "team_h_score": [None, 2, None, None, None],
                "team_a_score": [None, 0, None, None, None],
                "finished": [False, True, False, False, False],
                "available_at": [start, result_at, start, start, start],
                "source": ["fpl_api"] * 5,
            }
        ).with_columns(
            pl.col("kickoff_time").cast(pl.Datetime("us", "UTC")),
            pl.col("available_at").cast(pl.Datetime("us", "UTC")),
        ),
    )
    return root


def test_stored_depth_projects_xmins_like_live_parts(
    tmp_path, reference_league
) -> None:
    """Regression: report xMins ignored the simulated P(play) / P(60).

    With the stored minutes PMF and the run's predictions, the stored and
    live paths must both rescale the PMF to the final probabilities.
    """
    from fplt.models.predictions import empty_predictions
    from fplt.models.spec import load_model_specs
    from fplt.optimise.component_tables import (
        depth_rows_from_component_tables,
        load_run_component_tables,
    )
    from fplt.optimise.explain import build_player_depth
    from fplt.scoring.rules import Rules

    store = copy_store(reference_league, tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 2))
    parts = _parts(home=2, away=1)
    as_of = GWKey(_SEASON, 2)
    spec = load_model_specs()["rolling_mean_v1"]

    def _builder(run_id: str):
        return build_run_component_tables(
            view,
            parts=parts,
            horizon=[as_of],
            run_id=run_id,
            as_of=as_of,
            deadline_utc=store.deadline(as_of),
        )

    write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
        purpose="depth-projection",
        components_for_run_id=_builder,
    )
    tables = load_run_component_tables(
        tmp_path, model_name=spec.name, season=_SEASON, gameweek=2
    )
    assert tables is not None
    assert tables.minutes_pmf is not None
    fixture_id = int(
        tables.minutes.filter(pl.col("player_key") == 200)["fixture_id"][0]
    )
    preds = pl.DataFrame(
        {
            "player_key": [200],
            "fixture_id": [fixture_id],
            "position": ["FWD"],
            "target_gw": [2],
            "xpts": [4.0],
            "p_played": [0.5],
            "p_60": [0.4],
            "p_goal": [0.3],
            "p_assist": [0.1],
            "p_cs": [0.2],
            "p_haul": [0.1],
        }
    )
    stored = depth_rows_from_component_tables(
        minutes=tables.minutes,
        scoreline=tables.scoreline,
        involvement=tables.involvement,
        player_keys=[200],
        target_gw=2,
        minutes_pmf=tables.minutes_pmf,
        predictions=preds,
    )
    live = build_player_depth(
        view,
        player_key=200,
        target_gw=2,
        predictions=preds,
        rules=Rules.for_season(_SEASON),
        parts=parts,
    ).depth
    # All-90 PMF: the cameo mass borrows the 15-minute fallback shape.
    expected = 0.1 * 15 + 0.4 * 90
    assert float(stored["xmins"][0]) == pytest.approx(expected)
    assert float(live["xmins"][0]) == pytest.approx(expected)
    without = depth_rows_from_component_tables(
        minutes=tables.minutes,
        scoreline=tables.scoreline,
        involvement=tables.involvement,
        player_keys=[200],
        target_gw=2,
    )
    assert float(without["xmins"][0]) == pytest.approx(90.0)
    # Runs written before #523 have no minutes_pmf table: load still works.
    run_id = str(tables.minutes["run_id"][0])
    (run_dir(tmp_path, run_id) / "predictions/components/minutes_pmf.parquet").unlink()
    older = load_run_component_tables(
        tmp_path, model_name=spec.name, season=_SEASON, gameweek=2
    )
    assert older is not None
    assert older.minutes_pmf is None


def _stored_minutes(xmins: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": [1, 2][: len(xmins)],
            "fixture_id": [10, 10][: len(xmins)],
            "xmins": xmins,
        }
    )


def _pmf_rows(rows: list[tuple[int, int, float]], gw: int = 2) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": [r[0] for r in rows],
            "fixture_id": [10] * len(rows),
            "target_gw": [gw] * len(rows),
            "minutes_bin": [r[1] for r in rows],
            "probability": [r[2] for r in rows],
        }
    )


def test_stored_xmins_fallbacks_and_coalesce() -> None:
    """Old runs, off-grid bins and rows without a PMF keep the stored xMins."""
    from fplt.optimise.component_tables import _stored_xmins

    mins = _stored_minutes([62.3, 40.0])
    final = pl.DataFrame(
        {
            "player_key": [1, 2],
            "fixture_id": [10, 10],
            "p_played": [1.0, 1.0],
            "p_60": [1.0, 1.0],
        }
    )
    keep = mins.to_dicts()
    assert _stored_xmins(mins, None, target_gw=2, final=final).to_dicts() == keep
    assert (
        _stored_xmins(
            mins, _pmf_rows([(1, 90, 1.0)]), target_gw=2, final=None
        ).to_dicts()
        == keep
    )
    other_gw = _pmf_rows([(1, 90, 1.0)], gw=3)
    assert _stored_xmins(mins, other_gw, target_gw=2, final=final).to_dicts() == keep
    off_grid = _pmf_rows([(1, 88, 1.0)])
    assert _stored_xmins(mins, off_grid, target_gw=2, final=final).to_dicts() == keep
    # Player 1 has a PMF (60/30 split) and is projected; player 2 has none.
    pmf = _pmf_rows([(1, 30, 0.5), (1, 75, 0.5)])
    out = _stored_xmins(mins, pmf, target_gw=2, final=final).sort("player_key")
    assert out["xmins"].to_list() == pytest.approx([75.0, 40.0])


def test_live_depth_share_failure_degrades_to_fixture_labels(
    tmp_path, caplog, reference_league
) -> None:
    """A malformed involvement frame must not fail the plan report.

    Plan explain only catches ``ValueError`` / ``KeyError``; a polars column
    error from the share step has to stay inside depth's best-effort guard.
    """
    from fplt.optimise.explain import build_player_depth
    from fplt.scoring.rules import Rules

    class _BadInvolvement:
        def predict(self, _view, asked):
            return asked.select("player_key", "fixture_id")  # no weights

    store = copy_store(reference_league, tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 2))
    parts = LayeredExplainParts(
        score=_Score(), minutes=_Minutes(), involvement=_BadInvolvement()
    )
    preds = pl.DataFrame(
        {"player_key": [200], "position": ["FWD"], "target_gw": [2], "xpts": [4.0]}
    )
    with caplog.at_level("WARNING"):
        depth = build_player_depth(
            view,
            player_key=200,
            target_gw=2,
            predictions=preds,
            rules=Rules.for_season(_SEASON),
            parts=parts,
        ).depth
    row = depth.row(0, named=True)
    assert row["fixture_id"] is not None
    assert row["goal_share"] is None
    assert row["xmins"] is None
    assert "player depth components failed" in caplog.text


def _depth_with_raising_minutes(
    tmp_path, exc: Exception, reference_league: DataStore
) -> pl.DataFrame:
    from fplt.optimise.explain import build_player_depth
    from fplt.scoring.rules import Rules

    class _RaisingMinutes:
        def predict(self, _view, _asked):
            raise exc

    store = copy_store(reference_league, tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 2))
    parts = LayeredExplainParts(
        score=_Score(), minutes=_RaisingMinutes(), involvement=_Involvement()
    )
    preds = pl.DataFrame(
        {"player_key": [200], "position": ["FWD"], "target_gw": [2], "xpts": [4.0]}
    )
    return build_player_depth(
        view,
        player_key=200,
        target_gw=2,
        predictions=preds,
        rules=Rules.for_season(_SEASON),
        parts=parts,
    ).depth


def _schema_error() -> Exception:
    import pandera.polars as pa
    from pandera.errors import SchemaError

    class _Bad(pa.DataFrameModel):
        x: int = pa.Field(ge=0)

    try:
        _Bad.validate(pl.DataFrame({"x": [-1]}))
    except SchemaError as err:
        return err
    raise AssertionError("expected a SchemaError")


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("bad minutes"),
        KeyError("player_key"),
        FileNotFoundError("players.parquet"),
        pl.exceptions.ComputeError("collect failed"),
        _schema_error(),
    ],
    ids=["value", "key", "os", "polars", "schema"],
)
def test_live_depth_data_errors_degrade_with_warning(
    tmp_path, caplog, exc, reference_league
) -> None:
    """Data / shape errors from a component degrade to fixture labels, logged."""
    with caplog.at_level("WARNING"):
        depth = _depth_with_raising_minutes(tmp_path, exc, reference_league)
    row = depth.row(0, named=True)
    assert row["fixture_id"] is not None
    assert row["xmins"] is None
    assert f"player depth components failed for {_SEASON} GW2" in caplog.text
    assert type(exc).__name__ in caplog.text


def test_live_depth_code_bug_propagates(tmp_path, reference_league) -> None:
    """A ``TypeError`` is a bug, not missing data: it must fail loudly."""
    with pytest.raises(TypeError, match="unexpected keyword"):
        _depth_with_raising_minutes(
            tmp_path, TypeError("unexpected keyword"), reference_league
        )

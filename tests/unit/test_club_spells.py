"""Club as of each past match for mid-season movers (bug kind: meaning).

History code joined the latest ``players`` row onto past matches, so a
mover's matches before the move were labelled with his new club.
"""

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fplt.data.club_spells import club_spells, with_club_at_fixture
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.features.form import FEATURE_COLUMNS, training_frame
from fplt.features.registry import call_feature, get_feature
from fplt.models.components.involvement.rates import appearance_history
from fplt.models.direct import LGBMDirectPredictor
from fplt.models.direct.lgbm import (
    _club_as_of_match,  # pyright: ignore[reportPrivateUsage]
    _unique_appearances,  # pyright: ignore[reportPrivateUsage]
)
from fplt.models.spec import load_model_specs
from fplt.types import GWKey
from tests.builders import (
    SQUAD_AS_OF,
    SQUAD_HORIZON,
    SQUAD_PLAYED_GWS,
    SQUAD_SEASON,
    add_club_move,
    build_squad_league,
    squad_player_key,
)

_OLD_CLUB, _NEW_CLUB = 3, 7
_MOVER = squad_player_key(_OLD_CLUB, 9)


def _view(root: Path, *, move_gw: int | None) -> PITView:
    store = build_squad_league(DataStore(root))
    if move_gw is not None:
        add_club_move(store, player_key=_MOVER, team_key=_NEW_CLUB, gw=move_gw)
    return PITData(store).view(SQUAD_AS_OF)


def _mover_rows(view: PITView) -> pl.DataFrame:
    stats = view.latest(
        "player_fixture_stats", ["season", "player_key", "fixture_id"]
    ).collect()
    return (
        stats.filter(pl.col("player_key") == _MOVER)
        .select("season", "gw", "player_key", "fixture_id")
        .sort("gw", descending=True)
    )


def test_club_spells_keep_one_row_per_spell_and_a_return_is_a_new_spell(
    tmp_path: Path,
) -> None:
    store = build_squad_league(DataStore(tmp_path))
    add_club_move(store, player_key=_MOVER, team_key=_NEW_CLUB, gw=3)
    # A recapture of the same club is not a new spell; a return is.
    add_club_move(store, player_key=_MOVER, team_key=_NEW_CLUB, gw=4)
    add_club_move(store, player_key=_MOVER, team_key=_OLD_CLUB, gw=5)
    spells = club_spells(store.read("players")).filter(pl.col("player_key") == _MOVER)
    assert spells["team_key"].to_list() == [_OLD_CLUB, _NEW_CLUB, _OLD_CLUB]
    assert spells["spell_from"].to_list()[1:] == [
        store.deadline(GWKey(SQUAD_SEASON, 3)),
        store.deadline(GWKey(SQUAD_SEASON, 5)),
    ]


def test_past_matches_get_the_club_of_their_own_kickoff(tmp_path: Path) -> None:
    view = _view(tmp_path, move_gw=4)
    rows = _mover_rows(view)
    out = with_club_at_fixture(view, rows)
    # Same rows, same order, one column added.
    assert_frame_equal(out.drop("team_key"), rows)
    by_gw = dict(zip(out["gw"].to_list(), out["team_key"].to_list(), strict=True))
    assert by_gw == {
        gw: _OLD_CLUB if gw < 4 else _NEW_CLUB for gw in range(1, SQUAD_PLAYED_GWS + 1)
    }
    # The latest row, which history code used to join, is the new club only.
    latest = view.latest("players", ["season", "player_key"]).collect()
    assert latest.filter(pl.col("player_key") == _MOVER)["team_key"].to_list() == [
        _NEW_CLUB
    ]


def test_no_spell_before_kickoff_takes_the_side_that_is_one_of_his_clubs(
    tmp_path: Path,
) -> None:
    store = build_squad_league(DataStore(tmp_path))
    add_club_move(store, player_key=_MOVER, team_key=_NEW_CLUB, gw=5)
    late_start = store.deadline(GWKey(SQUAD_SEASON, 3))
    # Captures began at the GW3 deadline: GW1-2 kickoffs precede every spell.
    players = store.read("players").with_columns(
        pl.max_horizontal("available_at", pl.lit(late_start)).alias("available_at")
    )
    players.write_parquet(store.path("players"))
    view = PITData(store).view(SQUAD_AS_OF)
    rows = _mover_rows(view)
    sides = view.latest("fixtures", ["season", "fixture_id"]).collect()
    out = with_club_at_fixture(view, rows).join(
        sides, on=["season", "fixture_id"], how="left", validate="1:1"
    )
    for row in out.iter_rows(named=True):
        both = {row["team_h_key"], row["team_a_key"]} == {_OLD_CLUB, _NEW_CLUB}
        if row["gw"] in (1, 2):
            # Old club against the new one cannot be proven; else the old club.
            assert row["team_key"] == (None if both else _OLD_CLUB)
        else:
            assert row["team_key"] == (_OLD_CLUB if row["gw"] < 5 else _NEW_CLUB)


def test_unknown_player_gets_null_and_existing_team_key_is_refused(
    tmp_path: Path,
) -> None:
    view = _view(tmp_path, move_gw=None)
    stranger = pl.lit(999_999, dtype=pl.Int64).alias("player_key")
    rows = _mover_rows(view).with_columns(stranger)
    assert with_club_at_fixture(view, rows)["team_key"].null_count() == rows.height
    assert with_club_at_fixture(view, rows.clear()).columns == [
        *rows.columns,
        "team_key",
    ]
    with pytest.raises(ValueError, match="already carry team_key"):
        with_club_at_fixture(view, rows.with_columns(pl.lit(1).alias("team_key")))


def test_training_rows_before_a_move_do_not_change_when_the_player_moves(
    tmp_path: Path,
) -> None:
    """Kind guard (metamorphic): a later move leaves pre-move rows alone."""
    stayed = _view(tmp_path / "stayed", move_gw=None)
    moved = _view(tmp_path / "moved", move_gw=SQUAD_AS_OF.gw)
    base = training_frame(stayed, unique=True, with_keys=True)
    fixed = training_frame(moved, unique=True, with_keys=True, club_as_of_match=True)
    assert_frame_equal(fixed, base)
    # No mover: the two modes agree, so club_as_of_match only moves movers.
    assert_frame_equal(
        training_frame(stayed, unique=True, with_keys=True, club_as_of_match=True),
        base,
    )


def test_released_training_rows_label_pre_move_matches_with_the_new_club(
    tmp_path: Path,
) -> None:
    """The bug, pinned: v1 rows stay as released (context@1 trainers)."""
    stayed = _view(tmp_path / "stayed", move_gw=None)
    moved = _view(tmp_path / "moved", move_gw=SQUAD_AS_OF.gw)
    base = training_frame(stayed, unique=True, with_keys=True)
    v1 = training_frame(moved, unique=True, with_keys=True)
    mover = pl.col("player_key") == _MOVER
    assert_frame_equal(v1.filter(~mover), base.filter(~mover))
    # He never played for the new club, yet his rows are read from its side.
    assert not v1.filter(mover)["was_home"].equals(base.filter(mover)["was_home"])
    wrong = v1.filter(mover)["opponent_team"] != base.filter(mover)["opponent_team"]
    assert wrong.any()
    assert v1.select(FEATURE_COLUMNS).width == len(FEATURE_COLUMNS)


def test_context_v2_matches_v1_on_the_horizon_and_selects_the_fixed_rows(
    tmp_path: Path,
) -> None:
    view = _view(tmp_path, move_gw=SQUAD_AS_OF.gw)
    v1 = call_feature(get_feature("context", 1), view, SQUAD_HORIZON)
    v2 = call_feature(get_feature("context", 2), view, SQUAD_HORIZON)
    assert v1.height > 0
    assert_frame_equal(v2, v1, check_row_order=False)
    released = ["context@1", "rolling_form@2", "opponent_strength@1"]
    assert not _club_as_of_match(released)
    assert _unique_appearances(released)
    assert _club_as_of_match(["context@2", "rolling_form@1"])
    assert not _unique_appearances(["context@2", "rolling_form@1"])
    assert not _club_as_of_match(["context"])


def test_appearance_history_attaches_no_club(tmp_path: Path) -> None:
    view = _view(tmp_path, move_gw=4)
    history = appearance_history(view)
    assert "team_key" not in history.columns
    assert history["position"].null_count() == 0
    assert history.filter(pl.col("player_key") == _MOVER).height == SQUAD_PLAYED_GWS


@pytest.mark.slow
def test_a_later_move_leaves_other_players_forecasts_alone(tmp_path: Path) -> None:
    """End to end: with ``context@2`` the fit does not see the future club."""
    spec = load_model_specs()["lgbm_direct_v2"].model_copy(
        update={"features": ["context@2", "rolling_form@2", "opponent_strength@1"]}
    )
    forecasts: list[pl.DataFrame] = []
    for name, move_gw in (("stayed", None), ("moved", SQUAD_AS_OF.gw)):
        view = _view(tmp_path / name, move_gw=move_gw)
        model = LGBMDirectPredictor(spec)
        model.fit(view)
        out = model.predict(view, SQUAD_HORIZON)
        forecasts.append(
            out.filter(pl.col("player_key") != _MOVER).sort("player_key", "fixture_id")
        )
    assert forecasts[0].height > 0
    assert_frame_equal(forecasts[1], forecasts[0])

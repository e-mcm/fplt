"""Scoped ``PITView`` (F3, design §4.4): undeclared tables and columns vanish."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest

from fplt.data.pit import PITView, UndeclaredTableError
from fplt.types import GWKey

_AS_OF = GWKey("2024-25", 2)
_CUTOFF = datetime(2024, 8, 23, 17, 0, tzinfo=UTC)
_EARLY = datetime(2024, 8, 1, tzinfo=UTC)
_LATE = datetime(2024, 9, 1, tzinfo=UTC)


class _DictSource:
    """In-memory ``TableSource`` with two staged tables."""

    def __init__(self) -> None:
        self.frames = {
            "player_status": pl.DataFrame(
                {
                    "season": ["2023-24", "2024-25", "2024-25"],
                    "player_key": [1, 1, 2],
                    "available_at": [_EARLY, _EARLY, _LATE],
                    "chance_of_playing": [100.0, 75.0, 50.0],
                    "news": ["", "knock", "ill"],
                }
            ),
            "match_odds": pl.DataFrame(
                {
                    "season": ["2024-25", "2024-25"],
                    "team_h_key": [3, 3],
                    "team_a_key": [8, 8],
                    "kickoff_time": [_LATE, _LATE],
                    "odds_kind": ["closing_proxy", "prematch_captured"],
                    "available_at": [_LATE, _EARLY],
                    "home_prob": [0.5, 0.4],
                    "bookmaker": ["x", "y"],
                }
            ),
        }

    def table(self, name: str) -> pl.LazyFrame:
        return self.frames[name].lazy()

    def deadline(self, gw: GWKey) -> datetime:
        del gw
        return _EARLY


def _view() -> PITView:
    return PITView(as_of=_AS_OF, cutoff=_CUTOFF, _source=_DictSource())


def test_undeclared_table_raises_a_runtime_error_naming_table_and_owner() -> None:
    view = _view().scoped({"player_status": ["chance_of_playing"]}, owner="spec_a")
    with pytest.raises(UndeclaredTableError) as caught:
        view.table("match_odds")
    assert caught.value.table == "match_odds"
    assert caught.value.owner == "spec_a"
    assert "spec_a" in str(caught.value)
    assert "'match_odds'" in str(caught.value)
    assert isinstance(caught.value, RuntimeError)
    assert not isinstance(caught.value, ValueError | KeyError)
    with pytest.raises(UndeclaredTableError):
        view.latest("match_odds", by=["season"])
    with pytest.raises(UndeclaredTableError):
        view.closing_proxy_match_odds()


def test_frames_keep_declared_and_grain_key_columns_only() -> None:
    view = _view().scoped({"player_status": ["chance_of_playing"]}, owner="spec_a")
    frame = view.table("player_status").collect()
    assert frame.columns == [
        "season",
        "player_key",
        "available_at",
        "chance_of_playing",
    ]
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        view.table("player_status").select("news").collect()


def test_scoped_view_still_hides_rows_after_the_cutoff() -> None:
    view = _view().scoped({"player_status": ["chance_of_playing"]}, owner="spec_a")
    frame = view.table("player_status").collect()
    assert frame.get_column("player_key").to_list() == [1, 1]
    latest = view.latest("player_status", by=["season", "player_key"]).collect()
    assert latest.height == 2


def test_none_columns_keep_every_column() -> None:
    view = _view().scoped({"player_status": None}, owner="feat@1")
    frame = view.table("player_status").collect()
    assert "news" in frame.columns
    with pytest.raises(UndeclaredTableError) as caught:
        view.table("match_odds")
    assert caught.value.owner == "feat@1"


def test_closing_proxy_reads_through_a_scope_that_declares_match_odds() -> None:
    view = _view().scoped({"match_odds": ["home_prob"]}, owner="spec_a")
    frame = view.closing_proxy_match_odds().collect()
    assert frame.get_column("odds_kind").to_list() == ["closing_proxy"]
    assert "bookmaker" not in frame.columns
    assert frame.get_column("home_prob").to_list() == [0.5]


def test_rewind_and_season_window_keep_the_scope() -> None:
    view = _view().scoped({"player_status": ["news"]}, owner="spec_a")
    rewound = view.rewind(GWKey("2024-25", 1))
    assert rewound.cutoff == _EARLY
    with pytest.raises(UndeclaredTableError):
        rewound.table("match_odds")
    assert "chance_of_playing" not in rewound.table("player_status").collect().columns
    windowed = view.within_seasons({"2024-25"})
    with pytest.raises(UndeclaredTableError):
        windowed.table("match_odds")
    frame = windowed.table("player_status").collect()
    assert frame.get_column("season").unique().to_list() == ["2024-25"]
    assert "chance_of_playing" not in frame.columns
    scoped_after = (
        _view()
        .within_seasons({"2024-25"})
        .scoped({"player_status": ["news"]}, owner="spec_a")
    )
    assert scoped_after.table("player_status").collect().height == 1


def test_nested_scopes_intersect_and_name_the_scope_that_refused() -> None:
    parent = _view().scoped(
        {"player_status": ["chance_of_playing", "news"]}, owner="parent"
    )
    child = parent.scoped(
        {"player_status": ["news"], "match_odds": None}, owner="child"
    )
    frame = child.table("player_status").collect()
    assert "news" in frame.columns
    assert "chance_of_playing" not in frame.columns
    # The child declares match_odds but the parent does not: the parent refuses.
    with pytest.raises(UndeclaredTableError) as caught:
        child.table("match_odds")
    assert caught.value.owner == "parent"
    narrower = parent.scoped({"match_odds": None}, owner="child")
    with pytest.raises(UndeclaredTableError) as caught:
        narrower.table("player_status")
    assert caught.value.owner == "child"


def test_repeating_a_scope_returns_the_same_view() -> None:
    view = _view().scoped({"player_status": ["news"]}, owner="spec_a")
    assert view.scoped({"player_status": ("news",)}, owner="spec_a") is view
    assert view.scoped({"player_status": ["news"]}, owner="spec_b") is not view
    assert view.scoped({"player_status": None}, owner="spec_a") is not view


def test_cache_identity_includes_the_scope() -> None:
    base = _view()
    first = base.scoped({"player_status": ["news"]}, owner="spec_a")
    again = base.scoped({"player_status": ["news"]}, owner="spec_a")
    other = base.scoped({"player_status": ["chance_of_playing"]}, owner="spec_a")
    assert first.cache_identity == again.cache_identity
    assert first.cache_identity != base.cache_identity
    assert first.cache_identity != other.cache_identity
    hash(first.cache_identity)


def test_scoping_keeps_as_of_cutoff_and_build_id() -> None:
    view = PITView(
        as_of=_AS_OF, cutoff=_CUTOFF, _source=_DictSource(), build_id="b1"
    ).scoped({"player_status": None}, owner="spec_a")
    assert (view.as_of, view.cutoff, view.build_id) == (_AS_OF, _CUTOFF, "b1")

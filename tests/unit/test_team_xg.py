"""Opta team xG per fixture and its coverage diagnostic (synthetic data only)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from fplt.analysis.team_xg_coverage import team_xg_coverage
from fplt.cli import _team_xg_coverage
from fplt.data.pit import PITView
from fplt.data.team_xg import team_fixture_xg
from fplt.types import GWKey

_T0 = datetime(2024, 8, 1, tzinfo=UTC)
_KO = datetime(2024, 8, 17, 14, tzinfo=UTC)
_RESULT = _KO + timedelta(hours=3)
_LATE = _RESULT + timedelta(days=30)
_H, _A = 3, 7  # team keys


class _Source:
    def __init__(self, tables: dict[str, pl.DataFrame]) -> None:
        self._tables = tables

    def table(self, name: str) -> pl.LazyFrame:
        return self._tables[name].lazy()

    def deadline(self, gw: GWKey) -> datetime:  # pragma: no cover - unused stub
        raise NotImplementedError


def _fixture(
    fid: int,
    gw: int = 1,
    *,
    score: tuple[int, int] = (1, 0),
    season="2024-25",
    finished=True,
    at=_RESULT,
) -> dict[str, Any]:  # noqa: ANN001
    return {
        "season": season, "fixture_id": fid, "gw": gw, "team_h_key": _H,
        "team_a_key": _A, "kickoff_time": _KO, "team_h_score": score[0],
        "team_a_score": score[1], "finished": finished, "available_at": at,
        "source": "t",
    }  # fmt: skip


def _stat(
    pk: int, fid: int, minutes: int, xg: float | None, *, season="2024-25", at=_RESULT
) -> dict[str, Any]:  # noqa: ANN001
    return {
        "season": season, "fixture_id": fid, "player_key": pk,
        "minutes": minutes, "expected_goals": xg, "available_at": at,
    }  # fmt: skip


def _player(pk: int, team: int, *, season="2024-25", at=_T0) -> dict[str, Any]:  # noqa: ANN001
    return {"season": season, "player_key": pk, "team_key": team, "available_at": at}


_FX_SCHEMA = {
    "season": pl.String, "fixture_id": pl.Int64, "gw": pl.Int64,
    "team_h_key": pl.Int64, "team_a_key": pl.Int64,
    "kickoff_time": pl.Datetime("us", "UTC"), "team_h_score": pl.Int64,
    "team_a_score": pl.Int64, "finished": pl.Boolean,
    "available_at": pl.Datetime("us", "UTC"), "source": pl.String,
}  # fmt: skip
_ST_SCHEMA = {
    "season": pl.String, "fixture_id": pl.Int64, "player_key": pl.Int64,
    "minutes": pl.Int64, "expected_goals": pl.Float64,
    "available_at": pl.Datetime("us", "UTC"),
}  # fmt: skip
_PL_SCHEMA = {
    "season": pl.String, "player_key": pl.Int64, "team_key": pl.Int64,
    "available_at": pl.Datetime("us", "UTC"),
}  # fmt: skip
_US_SCHEMA = {"season": pl.String, "available_at": pl.Datetime("us", "UTC")}


def _view(fixtures=(), stats=(), players=(), understat=(), cutoff=_LATE) -> PITView:  # noqa: ANN001
    tables = {
        "fixtures": pl.DataFrame(list(fixtures), schema=_FX_SCHEMA),
        "player_fixture_stats": pl.DataFrame(list(stats), schema=_ST_SCHEMA),
        "players": pl.DataFrame(list(players), schema=_PL_SCHEMA),
        "understat_team_matches": pl.DataFrame(list(understat), schema=_US_SCHEMA),
    }
    return PITView(as_of=GWKey("2024-25", 1), cutoff=cutoff, _source=_Source(tables))


def _roster() -> list[dict[str, Any]]:
    return [
        _player(1, _H),
        _player(2, _H),
        _player(3, _H),
        _player(4, _A),
        _player(5, _A),
    ]


def _row(frame: pl.DataFrame, fid: int, team: int) -> dict[str, Any]:
    return frame.filter(
        (pl.col("fixture_id") == fid) & (pl.col("team_key") == team)
    ).to_dicts()[0]


def test_complete_fixture_sums_both_sides() -> None:
    stats = [
        _stat(1, 1, 90, 0.5), _stat(2, 1, 60, 0.3), _stat(3, 1, 0, None),
        _stat(4, 1, 90, 0.2), _stat(5, 1, 90, 0.1),
    ]  # fmt: skip
    out = team_fixture_xg(_view([_fixture(1)], stats, _roster()))
    home, away = _row(out, 1, _H), _row(out, 1, _A)
    assert out.height == 2
    assert home["xg_for"] == pytest.approx(0.8)
    assert home["xg_against"] == pytest.approx(0.3)
    assert away["xg_for"] == pytest.approx(0.3)
    assert away["xg_against"] == pytest.approx(0.8)
    assert home["complete"]
    assert away["complete"]
    assert home["is_home"]
    assert not away["is_home"]
    assert (home["goals_for"], home["goals_against"]) == (1, 0)
    assert home["opponent_key"] == _A


def test_incomplete_side_is_null_and_poisons_opponent_against() -> None:
    stats = [_stat(1, 1, 90, 0.5), _stat(2, 1, 45, None), _stat(4, 1, 90, 0.2)]
    out = team_fixture_xg(_view([_fixture(1)], stats, _roster()))
    home, away = _row(out, 1, _H), _row(out, 1, _A)
    assert home["xg_for"] is None
    assert away["xg_against"] is None
    assert away["xg_for"] == pytest.approx(0.2)
    assert home["xg_against"] == pytest.approx(0.2)
    assert not home["complete"]
    assert not away["complete"]


def test_fixture_without_stats_is_incomplete_but_keeps_goals() -> None:
    out = team_fixture_xg(_view([_fixture(1, score=(2, 2))]))
    row = _row(out, 1, _H)
    assert row["xg_for"] is None
    assert not row["complete"]
    assert row["goals_for"] == 2
    assert row["available_at"] == _RESULT


def test_all_zero_minutes_side_is_incomplete() -> None:
    stats = [_stat(1, 1, 0, 0.0), _stat(4, 1, 90, 0.2)]
    out = team_fixture_xg(_view([_fixture(1)], stats, _roster()))
    assert _row(out, 1, _H)["xg_for"] is None


def test_blank_gameweek_and_unfinished_fixture_produce_no_rows() -> None:
    fixtures = [_fixture(1, gw=1), _fixture(2, gw=3, finished=False)]  # gw 2 is blank
    out = team_fixture_xg(_view(fixtures, [_stat(1, 1, 90, 0.5)], _roster()))
    assert out["gw"].unique().to_list() == [1]
    assert out.height == 2


def test_double_gameweek_gives_one_row_per_fixture() -> None:
    stats = [
        _stat(1, 1, 90, 0.5), _stat(4, 1, 90, 0.1),
        _stat(1, 2, 90, 1.5), _stat(4, 2, 90, 0.4),
    ]  # fmt: skip
    out = team_fixture_xg(_view([_fixture(1), _fixture(2)], stats, _roster()))
    assert out.filter(pl.col("team_key") == _H).height == 2
    assert _row(out, 1, _H)["xg_for"] == pytest.approx(0.5)
    assert _row(out, 2, _H)["xg_for"] == pytest.approx(1.5)
    assert _row(out, 2, _H)["xg_against"] == pytest.approx(0.4)


def test_own_goal_is_in_the_score_but_not_in_xg() -> None:
    # Away side scored 0 from shots; the 1-0 home win came from an own goal.
    stats = [_stat(1, 1, 90, 0.0), _stat(4, 1, 90, 0.0)]
    out = team_fixture_xg(_view([_fixture(1, score=(1, 0))], stats, _roster()))
    home = _row(out, 1, _H)
    assert home["goals_for"] == 1
    assert home["xg_for"] == 0.0


def test_latest_stat_row_wins() -> None:
    stats = [
        _stat(1, 1, 90, 9.0, at=_RESULT),
        _stat(1, 1, 90, 0.5, at=_RESULT + timedelta(hours=1)),  # corrected capture
        _stat(4, 1, 90, 0.2),
    ]  # fmt: skip
    out = team_fixture_xg(_view([_fixture(1)], stats, _roster()))
    home = _row(out, 1, _H)
    assert home["xg_for"] == pytest.approx(0.5)
    assert home["available_at"] == _RESULT + timedelta(hours=1)


def test_player_mapped_to_other_club_makes_fixture_incomplete() -> None:
    # Season-level players row says club 99 (his final club), but he played
    # for the home side in this fixture: silent undercount must not happen.
    players = [_player(1, 99), _player(2, _H), _player(4, _A)]
    stats = [_stat(1, 1, 90, 0.5), _stat(2, 1, 90, 0.2), _stat(4, 1, 90, 0.2)]
    out = team_fixture_xg(_view([_fixture(1)], stats, players))
    for team in (_H, _A):
        row = _row(out, 1, team)
        assert row["unmapped"]
        assert row["xg_for"] is None
        assert row["xg_against"] is None
        assert not row["complete"]
    # A zero-minute unmapped player does not taint the fixture.
    stats = [_stat(1, 1, 0, None), _stat(2, 1, 90, 0.2), _stat(4, 1, 90, 0.2)]
    out = team_fixture_xg(_view([_fixture(1)], stats, players))
    assert _row(out, 1, _H)["complete"]
    assert not _row(out, 1, _H)["unmapped"]


def test_mid_season_transfer_uses_team_at_stat_time() -> None:
    players = [
        _player(1, 99),
        _player(1, _H, at=_RESULT - timedelta(days=1)),
        _player(4, _A),
    ]
    stats = [_stat(1, 1, 90, 0.5), _stat(4, 1, 90, 0.2)]
    out = team_fixture_xg(_view([_fixture(1)], stats, players))
    assert _row(out, 1, _H)["xg_for"] == pytest.approx(0.5)


def test_leakage_fixture_invisible_before_available_at() -> None:
    fixtures = [_fixture(1)]
    stats = [_stat(1, 1, 90, 0.5), _stat(4, 1, 90, 0.2)]
    before = _view(fixtures, stats, _roster(), cutoff=_RESULT - timedelta(seconds=1))
    assert team_fixture_xg(before).is_empty()
    at = _view(fixtures, stats, _roster(), cutoff=_RESULT)
    assert team_fixture_xg(at).height == 2


def test_leakage_late_stats_do_not_leak_into_visible_fixture() -> None:
    late = _RESULT + timedelta(days=2)
    stats = [_stat(1, 1, 90, 0.5), _stat(2, 1, 90, 7.0, at=late), _stat(4, 1, 90, 0.2)]
    out = team_fixture_xg(_view([_fixture(1)], stats, _roster(), cutoff=_RESULT))
    assert _row(out, 1, _H)["xg_for"] == pytest.approx(0.5)


def test_available_at_never_precedes_result() -> None:
    early = _KO  # stats stamped before the result row
    stats = [_stat(1, 1, 90, 0.5, at=early), _stat(4, 1, 90, 0.2, at=early)]
    out = team_fixture_xg(_view([_fixture(1)], stats, _roster()))
    assert (out["available_at"] >= _RESULT).all()


def test_empty_tables_give_empty_frame() -> None:
    assert team_fixture_xg(_view()).is_empty()


def _two_seasons() -> PITView:
    fixtures = [
        _fixture(1, season="2023-24"),
        _fixture(2, season="2023-24"),
        _fixture(3),
    ]
    players = [
        *_roster(),
        *(_player(p["player_key"], p["team_key"], season="2023-24") for p in _roster()),
    ]
    stats = [
        _stat(1, 1, 90, 1.0, season="2023-24"), _stat(4, 1, 90, 0.4, season="2023-24"),
        _stat(1, 2, 90, None, season="2023-24"), _stat(4, 2, 90, 0.4, season="2023-24"),
        _stat(1, 3, 90, 0.5), _stat(4, 3, 90, 0.5),
    ]  # fmt: skip
    return _view(fixtures, stats, players)


def test_coverage_per_season_without_understat() -> None:
    out = team_xg_coverage(_two_seasons())
    old, new = (
        out.filter(pl.col("season") == s).to_dicts()[0] for s in ("2023-24", "2024-25")
    )
    assert (old["n_fixtures"], old["n_complete"]) == (2, 1)
    assert old["share_complete"] == pytest.approx(0.5)
    assert old["mean_xg"] == pytest.approx(
        0.7
    )  # (1.0 + 0.4) / 2 over the complete fixture
    assert old["mean_goals"] == pytest.approx(0.5)  # 1-0 scoreline
    assert new["share_complete"] == 1.0
    assert old["understat_status"] == new["understat_status"] == "absent"
    assert old["understat_share"] == 0.0


def test_coverage_reports_understat_rows_when_present() -> None:
    view = _two_seasons()
    rows = [{"season": "2024-25", "available_at": _T0}] * 5  # > 2 per fixture: clipped
    view = _view(
        view.table("fixtures").collect().to_dicts(),
        view.table("player_fixture_stats").collect().to_dicts(),
        view.table("players").collect().to_dicts(),
        rows,
    )
    out = team_xg_coverage(view)
    new = out.filter(pl.col("season") == "2024-25").to_dicts()[0]
    old = out.filter(pl.col("season") == "2023-24").to_dicts()[0]
    assert new["understat_status"] == "present"
    assert new["understat_share"] == 1.0
    assert old["understat_status"] == "absent"


def test_coverage_counts_unmapped_fixtures() -> None:
    stats = [_stat(1, 1, 90, 0.5), _stat(4, 1, 90, 0.2)]
    out = team_xg_coverage(
        _view([_fixture(1)], stats, [_player(1, 99), _player(4, _A)])
    )
    assert out["n_unmapped"].to_list() == [1]
    assert out["n_complete"].to_list() == [0]


def test_coverage_with_no_complete_fixture_has_null_means() -> None:
    out = team_xg_coverage(_view([_fixture(1)]))
    assert out["mean_xg"].to_list() == [None]
    assert out["share_complete"].to_list() == [0.0]


def test_cli_prints_coverage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake_from_build(_dir: Any, build_id: str, **_kw: Any) -> PITView:
        seen["build_id"] = build_id
        return _two_seasons()

    monkeypatch.setattr("fplt.store.builds.latest_build_id", lambda _d: "latest")
    monkeypatch.setattr(PITView, "from_build", staticmethod(fake_from_build))
    _team_xg_coverage(SimpleNamespace(build_id=None))
    assert seen["build_id"] == "latest"
    assert "2023-24" in capsys.readouterr().out
    _team_xg_coverage(SimpleNamespace(build_id="given"))
    assert seen["build_id"] == "given"


def test_cli_without_build_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fplt.store.builds.latest_build_id", lambda _d: None)
    with pytest.raises(SystemExit, match="no curated build"):
        _team_xg_coverage(SimpleNamespace(build_id=None))

"""MissingDataError names the table, column, season and GW (F4, design §5.2)."""

from fplt.data.coverage import MissingDataError


def test_predict_error_names_the_gameweek() -> None:
    err = MissingDataError("player_status", "ep_next", "2026-27", 11, 0.25, 1.0)
    assert str(err) == (
        "player_status.ep_next covers 25.0% of expected entities in "
        "2026-27 GW11, below the required 100.0%"
    )
    assert (err.table, err.column, err.season, err.gw) == (
        "player_status",
        "ep_next",
        "2026-27",
        11,
    )
    assert (err.coverage, err.required) == (0.25, 1.0)


def test_training_error_names_the_season() -> None:
    err = MissingDataError("match_odds", "home_odds", "2019-20", None, 0.0, 0.95)
    assert "in season 2019-20, below the required 95.0%" in str(err)
    assert err.gw is None


def test_value_error_handlers_cannot_swallow_it() -> None:
    err = MissingDataError("players", "position", "2024-25", 1, 0.0, 1.0)
    assert isinstance(err, RuntimeError)
    assert not isinstance(err, ValueError | KeyError)

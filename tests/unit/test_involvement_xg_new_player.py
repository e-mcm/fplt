"""``new_player_prior``: a player with no history is not forecast to never score."""

import tempfile
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import fplt.models.components.involvement  # noqa: F401 — registers the component
import fplt.models.composite  # noqa: F401 — registers the layered predictor
from fplt.automation.production import load_production_ops
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.component_params import InvolvementXgParams
from fplt.models.components.involvement.rates import MissingInvolvementRateError
from fplt.models.components.involvement.xg import InvolvementXg
from fplt.models.components.involvement.xg_gamma import InvolvementXgGamma
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import spec_hash
from fplt.types import GWKey
from tests.unit.test_involvement_xg import (
    _SEASON,
    _START,
    _deadline,
    _row,
    _status,
    _store,
    _ust,
    _utc,
    _xg_spec,
)

_NEW = "involvement_xg_newplayer_v1"
_FORK = "dc_layered_newplayer_prior_v1"


def _add_players(store: DataStore, new: list[tuple[int, str, int]]) -> DataStore:
    """List ``(player_key, position, team_key)`` players who have no stats rows."""
    extra = _utc(
        pl.DataFrame(
            {
                "season": [_SEASON] * len(new),
                "player_key": [player for player, _, _ in new],
                "element_id": [player for player, _, _ in new],
                "team_key": [team for _, _, team in new],
                "position": [position for _, position, _ in new],
                "web_name": [str(player) for player, _, _ in new],
                "available_at": [_START] * len(new),
                "source": ["fpl_api"] * len(new),
            }
        )
    )
    players = pl.concat(
        [store.read("players"), extra.select(store.read("players").columns)]
    )
    store.path("players").unlink()
    store.write("players", players)
    return store


def _weights(
    store: DataStore,
    ask: list[int],
    *,
    cls: type[InvolvementXg] = InvolvementXg,
    **params: object,
) -> dict[int, tuple[float, float]]:
    view = PITData(store).view(GWKey(_SEASON, 3))
    spec = _xg_spec(**params)
    model = cls(
        spec.model_copy(update={"kind": "involvement_xg_gamma"})
        if cls is InvolvementXgGamma
        else spec
    )
    model.fit(view)
    frame = model.predict(
        view, pl.DataFrame({"player_key": ask, "fixture_id": [9] * len(ask)})
    )
    return {
        int(row["player_key"]): (row["goal_weight"], row["assist_weight"])
        for row in frame.iter_rows(named=True)
    }


def _signing_store(root: Path) -> DataStore:
    """Team 1: a FWD with 2 goals, a MID with 1 assist, and FWD 3 with no rows."""
    store = _store(
        root,
        fpl=[_row(1, "FWD", 1, goals=2), _row(2, "MID", 1, assists=1)],
        understat=[],
    )
    return _add_players(store, [(3, "FWD", 1)])


def test_default_forecasts_a_no_history_player_to_never_score(tmp_path: Path) -> None:
    """The bug, pinned: the released default gives the new signing weight 0."""
    store = _signing_store(tmp_path)
    default = _weights(store, [1, 2, 3])
    assert default == {1: (1.0, 0.0), 2: (0.0, 1.0), 3: (0.0, 0.0)}
    assert _weights(store, [1, 2, 3], new_player_prior="zero") == default


def test_position_prior_gives_a_no_history_player_his_position_rate(
    tmp_path: Path,
) -> None:
    """Regression: FWD 3 takes the FWD rate (2 goals per 90), not 0."""
    got = _weights(_signing_store(tmp_path), [1, 2, 3], new_player_prior="position")
    # On-pitch goal involvement is player 1's 2.0 x 1 ninety; 3 has no minutes.
    assert got[3] == (pytest.approx(1.0), 0.0)
    assert got[1] == (pytest.approx(1.0), 0.0)
    assert got[2] == (0.0, pytest.approx(1.0))


def test_position_prior_blends_xg_and_goals_like_a_fitted_rate(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, goals=2, expected_goals=1.0, expected_assists=0.5)],
        understat=[],
    )
    _add_players(store, [(3, "FWD", 1)])
    got = _weights(store, [1, 3], new_player_prior="position", xg_blend=0.5)
    # Both rates are 0.5 * 1.0 + 0.5 * 2.0 = 1.5 goals per 90.
    assert got[3] == pytest.approx(got[1])
    assert got[3] == (pytest.approx(1.0), pytest.approx(1.0))


def test_position_prior_uses_understat_only_for_positions_fpl_xg_lacks(
    tmp_path: Path,
) -> None:
    store = _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, expected_goals=1.0, expected_assists=0.0),
            _row(2, "MID", 1, goals=1),
        ],
        understat=[_ust(1, 1, xg=9.0), _ust(2, 1, xg=0.5, xa=0.25)],
    )
    _add_players(store, [(3, "FWD", 1), (4, "MID", 1)])
    got = _weights(store, [1, 2, 3, 4], new_player_prior="position", xg_blend=1.0)
    # FWD: FPL-native xG 1.0 wins over Understat 9.0. MID: Understat 0.5.
    assert got[3][0] == pytest.approx(1.0 / 1.5)
    assert got[4][0] == pytest.approx(0.5 / 1.5)
    off = _weights(
        store,
        [1, 2, 3, 4],
        new_player_prior="position",
        xg_blend=1.0,
        use_understat=False,
    )
    # Without Understat the MID rate is the FPL goals rate, 1 per 90.
    assert off[4][0] == pytest.approx(1.0 / 2.0)


def test_taker_bonuses_add_to_the_position_rate(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, goals=1), _row(2, "MID", 1, goals=1)],
        understat=[],
        status=[
            _status(1),
            _status(3, order=1),
            _status(4, corners_order=1),
        ],
    )
    _add_players(store, [(3, "FWD", 1), (4, "MID", 1)])
    got = _weights(
        store,
        [1, 2, 3, 4],
        new_player_prior="position",
        penalty_bonus=0.5,
        use_set_piece_orders=True,
        set_piece_bonus=0.25,
    )
    # Position rates are 1 goal per 90; on-pitch involvement is 2.0.
    assert got[3][0] == pytest.approx(1.5 / 2.0)
    assert got[4][0] == pytest.approx(1.25 / 2.0)
    event = _weights(
        store, [1, 2, 3], new_player_prior="position", use_penalty_event=True
    )
    assert event[3][0] == pytest.approx(1.0 / 2.0)


def test_missing_position_rate_raises_a_named_error(tmp_path: Path) -> None:
    store = _signing_store(tmp_path)
    _add_players(store, [(4, "GK", 1), (5, "AM", 1)])
    view = PITData(store).view(GWKey(_SEASON, 3))
    model = InvolvementXg(_xg_spec(new_player_prior="position"))
    model.fit(view)
    ask = pl.DataFrame({"player_key": [3, 4, 5, 6], "fixture_id": [9] * 4})
    with pytest.raises(MissingInvolvementRateError) as caught:
        model.predict(view, ask)
    message = str(caught.value)
    # 3 (FWD) has a rate; GK has no minutes yet, AM is no position, 6 is unlisted.
    assert "{4: 'GK', 5: 'AM', 6: None}" in message
    assert "2024-25" in message
    assert "['FWD', 'MID']" in message
    assert "involvement_xg" in message


def test_before_any_minutes_the_team_still_splits_evenly(tmp_path: Path) -> None:
    """No position has a rate at a cold start, so nobody "should have one"."""
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, minutes=0), _row(2, "MID", 1, minutes=0)],
        understat=[],
    )
    _add_players(store, [(3, "FWD", 1)])
    got = _weights(store, [1, 2, 3], new_player_prior="position")
    third = pytest.approx(1 / 3)
    assert got == {1: (third, third), 2: (third, third), 3: (third, third)}


def test_position_rate_ignores_rows_after_the_cutoff(tmp_path: Path) -> None:
    """Leakage: goals that land after the deadline do not move the prior."""
    store = _signing_store(tmp_path)
    before = _weights(store, [1, 2, 3], new_player_prior="position")
    stats = store.read("player_fixture_stats")
    late = stats.filter(pl.col("player_key") == 1).with_columns(
        pl.lit(2).cast(stats.schema["gw"]).alias("gw"),
        pl.lit(2).cast(stats.schema["fixture_id"]).alias("fixture_id"),
        pl.lit(0).cast(stats.schema["goals_scored"]).alias("goals_scored"),
        pl.lit(_deadline(3) + timedelta(hours=1))
        .cast(stats.schema["available_at"])
        .alias("available_at"),
    )
    store.path("player_fixture_stats").unlink()
    store.write("player_fixture_stats", pl.concat([stats, late]))
    assert _weights(store, [1, 2, 3], new_player_prior="position") == before
    view = PITData(store).view(GWKey(_SEASON, 3))
    model = InvolvementXg(_xg_spec(new_player_prior="position"))
    model.fit(view)
    assert model._prior["FWD"] == (pytest.approx(2.0), 0.0)
    # Visible before the deadline, the same row halves the FWD rate.
    store.path("player_fixture_stats").unlink()
    store.write(
        "player_fixture_stats",
        pl.concat([stats, late.with_columns(available_at=stats["available_at"][0])]),
    )
    model.fit(PITData(store).view(GWKey(_SEASON, 3)))
    assert model._prior["FWD"] == (pytest.approx(1.0), 0.0)


def test_gamma_kind_inherits_the_prior(tmp_path: Path) -> None:
    store = _signing_store(tmp_path)
    plain = _weights(store, [1, 2, 3], new_player_prior="position")
    assert (
        _weights(store, [1, 2, 3], cls=InvolvementXgGamma, new_player_prior="position")
        == plain
    )


def test_default_mode_never_builds_or_applies_priors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing specs take the released code path: no prior work at all."""

    def _fail(*_: object, **__: object) -> None:
        raise AssertionError("the default mode must not touch the prior path")

    monkeypatch.setattr("fplt.models.components.involvement.xg._position_priors", _fail)
    monkeypatch.setattr(InvolvementXg, "_rates_with_priors", _fail)
    store = _signing_store(tmp_path)
    assert _weights(store, [1, 2, 3])[3] == (0.0, 0.0)
    assert InvolvementXgParams().new_player_prior == "zero"
    with pytest.raises(ValueError, match="new_player_prior"):
        InvolvementXg(_xg_spec(new_player_prior="league"))


def _involvement_nodes(spec: ModelSpec) -> list[ModelSpec]:
    nodes = [spec] if spec.kind.startswith("involvement") else []
    for child in spec.components.values():
        nodes.extend(_involvement_nodes(child))
    return nodes


def test_only_the_new_specs_turn_the_prior_on() -> None:
    specs = load_model_specs()
    on = {
        name
        for name, spec in specs.items()
        if any(
            node.params.get("new_player_prior", "zero") != "zero"
            for node in _involvement_nodes(spec)
        )
    }
    assert on == {_NEW, _FORK}


def test_fork_is_production_with_one_lever_and_production_does_not_use_it() -> None:
    specs = load_model_specs()
    ops = load_production_ops(environ={})
    live = set(ops.models) | {line.spec for line in ops.lines}
    assert not live & {_NEW, _FORK}
    # The fork extends the spec that was production when it was written (v3).
    base, fork = specs["dc_layered_lgbm_minutes_v3"], specs[_FORK]
    assert spec_hash(fork.components["involvement"]) == spec_hash(specs[_NEW])
    params = dict(fork.components["involvement"].params)
    assert params.pop("new_player_prior") == "position"
    undone = fork.model_copy(
        update={
            "name": base.name,
            "components": {
                **fork.components,
                "involvement": base.components["involvement"].model_copy(
                    update={"params": params}
                ),
            },
        }
    )
    assert spec_hash(undone) == spec_hash(base)


_ROWS = st.lists(
    st.tuples(
        st.sampled_from([0, 30, 90]),
        st.integers(0, 3),
        st.integers(0, 2),
        st.one_of(st.none(), st.floats(0.0, 2.0)),
    ),
    min_size=4,
    max_size=4,
)
_POSITIONS = st.sampled_from(["DEF", "MID", "FWD"])


@pytest.mark.timeout(120)
@settings(max_examples=15, deadline=None)
@given(rows=_ROWS, rated=st.lists(_POSITIONS, min_size=4, max_size=4), new=_POSITIONS)
def test_prior_only_moves_no_history_players(
    rows: list[tuple[int, int, int, float | None]], rated: list[str], new: str
) -> None:
    """Weights stay valid and the prior never moves a player who has minutes.

    A no-history player has no window minutes, so he adds nothing to his
    team's expected on-pitch involvement (``team_weights``).
    """
    fpl = [
        _row(
            player,
            rated[player - 1],
            1 + player % 2,
            minutes=minutes,
            goals=goals,
            assists=assists,
            expected_goals=xg,
            expected_assists=None if xg is None else xg / 2,
        )
        for player, (minutes, goals, assists, xg) in enumerate(rows, start=1)
    ]
    with tempfile.TemporaryDirectory() as root:
        store = _store(Path(root), fpl=fpl, understat=[])
        if not any(row["position"] == new and row["minutes"] for row in fpl):
            new = next((str(row["position"]) for row in fpl if row["minutes"]), new)
        _add_players(store, [(5, new, 1), (6, new, 2)])
        ask = [1, 2, 3, 4, 5, 6]
        zero = _weights(store, ask, shrinkage=5.0, xg_blend=0.7)
        prior = _weights(
            store, ask, shrinkage=5.0, xg_blend=0.7, new_player_prior="position"
        )
    assert all(value >= 0.0 for pair in prior.values() for value in pair)
    for team in (1, 2):
        mates = [player for player in (1, 2, 3, 4) if 1 + player % 2 == team]
        for index in (0, 1):
            on_pitch = sum(
                zero[player][index] * rows[player - 1][0] / 90.0 for player in mates
            )
            if on_pitch == pytest.approx(1.0):
                for player in mates:
                    assert prior[player][index] == pytest.approx(zero[player][index])
                    assert zero[4 + team][index] == 0.0

"""Understat xG involvement blends with FPL rates and calibrates sim knobs."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

import fplt.models.components.involvement  # noqa: F401 — registers the component
import fplt.models.composite  # noqa: F401 — registers the layered predictor
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.components.involvement.rates import (
    current_teams,
    position_goal_assist_rates,
)
from fplt.models.components.involvement.xg import InvolvementXg, _blend_rate
from fplt.models.composite import CompositePredictor, _apply_involvement_sim_params
from fplt.models.spec import ModelSpec, get_component, load_model_specs
from fplt.types import GWKey

_SEASON = "2024-25"
_START = datetime(2024, 8, 1, tzinfo=UTC)
_ASK = pl.DataFrame({"player_key": [1, 2], "fixture_id": [9, 9]})


def _xg_spec(**params: object) -> ModelSpec:
    return ModelSpec(
        name="involvement_xg",
        kind="involvement_xg",
        params={
            "window": 10,
            "shrinkage": 0,
            "penalty_bonus": 0.3,
            "xg_blend": 1.0,
            **params,
        },
    )


def test_spec_registers_as_a_component() -> None:
    specs = load_model_specs()
    assert get_component("involvement_xg") is InvolvementXg
    assert specs["involvement_xg_v1"].params["xg_blend"] == 0.7


def test_pure_xg_gives_the_high_xg_player_the_share(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, goals=0), _row(2, "FWD", 1, goals=2)],
        understat=[
            _ust(1, 1, xg=1.0, xa=0.0),
            _ust(2, 1, xg=0.0, xa=0.5),
        ],
    )
    frame = _predict(store)
    by_player = {row["player_key"]: row for row in frame.iter_rows(named=True)}
    assert by_player[1]["goal_weight"] == pytest.approx(1.0)
    assert by_player[2]["goal_weight"] == pytest.approx(0.0)
    assert by_player[1]["assist_weight"] == pytest.approx(0.0)
    assert by_player[2]["assist_weight"] == pytest.approx(1.0)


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


def test_use_understat_false_never_reads_understat(tmp_path: Path) -> None:
    """The F6 gate: no Understat read, so FPL goals decide (design §5.2)."""
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, goals=0), _row(2, "FWD", 1, goals=2)],
        understat=[_ust(1, 1, xg=1.0, xa=0.0), _ust(2, 1, xg=0.0, xa=0.5)],
    )
    as_of = GWKey(_SEASON, 3)
    frames: dict[bool, pl.DataFrame] = {}
    for flag in (True, False):
        source = _Recording(store)
        view = PITView(as_of=as_of, cutoff=store.deadline(as_of), _source=source)
        model = InvolvementXg(_xg_spec(use_understat=flag))
        model.fit(view)
        frames[flag] = model.predict(view, _ASK)
        assert ("understat_player_matches" in source.seen) is flag
    goal = {
        flag: dict(
            zip(
                frame["player_key"].to_list(),
                frame["goal_weight"].to_list(),
                strict=True,
            )
        )
        for flag, frame in frames.items()
    }
    assert goal[True] == pytest.approx({1: 1.0, 2: 0.0})
    assert goal[False] == pytest.approx({1: 0.0, 2: 1.0})


def test_use_understat_is_a_no_op_when_understat_is_empty(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, goals=1, expected_goals=0.4, expected_assists=0.1),
            _row(2, "MID", 1, assists=1, expected_goals=0.2, expected_assists=0.6),
        ],
        understat=[],
    )
    on = _predict(store, xg_blend=0.7)
    off = _predict(store, xg_blend=0.7, use_understat=False)
    assert on.equals(off)


def test_missing_understat_falls_back_to_fpl(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, goals=2), _row(2, "DEF", 1, assists=1)],
        understat=[],
    )
    frame = _predict(store, xg_blend=0.7)
    by_player = {row["player_key"]: row for row in frame.iter_rows(named=True)}
    assert by_player[1]["goal_weight"] == pytest.approx(1.0)
    assert by_player[2]["assist_weight"] == pytest.approx(1.0)


def test_fpl_native_xg_used_when_understat_empty(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, goals=0, expected_goals=1.0, expected_assists=0.0),
            _row(2, "FWD", 1, goals=2, expected_goals=0.0, expected_assists=0.5),
        ],
        understat=[],
    )
    frame = _predict(store, xg_blend=1.0)
    by_player = {row["player_key"]: row for row in frame.iter_rows(named=True)}
    assert by_player[1]["goal_weight"] == pytest.approx(1.0)
    assert by_player[2]["goal_weight"] == pytest.approx(0.0)
    assert by_player[1]["assist_weight"] == pytest.approx(0.0)
    assert by_player[2]["assist_weight"] == pytest.approx(1.0)


def test_fpl_native_xg_prefers_over_understat(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, expected_goals=1.0, expected_assists=0.0),
            _row(2, "FWD", 1, expected_goals=0.0, expected_assists=0.0),
        ],
        understat=[
            _ust(1, 1, xg=0.0),
            _ust(2, 1, xg=1.0),
        ],
    )
    frame = _predict(store, xg_blend=1.0)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[1] == pytest.approx(1.0)
    assert weights[2] == pytest.approx(0.0)


def test_fpl_native_xg_respects_pit_cutoff(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, expected_goals=0.0, expected_assists=0.0),
            _row(2, "FWD", 1, expected_goals=0.0, expected_assists=0.0),
        ],
        understat=[],
    )
    late = store.read("player_fixture_stats").with_columns(
        pl.when(pl.col("player_key") == 1)
        .then(pl.lit(1.0))
        .otherwise(pl.col("expected_goals"))
        .alias("expected_goals"),
        pl.when(pl.col("player_key") == 1)
        .then(pl.lit(_deadline(3) + timedelta(hours=1)))
        .otherwise(pl.col("available_at"))
        .alias("available_at"),
    )
    store.path("player_fixture_stats").unlink()
    store.write("player_fixture_stats", late)
    frame = _predict(store, xg_blend=1.0)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    # Player 1's xG is after the GW3 deadline → invisible; equal shares.
    assert weights[1] == pytest.approx(0.5)
    assert weights[2] == pytest.approx(0.5)


def test_blend_mixes_xg_and_goals(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, goals=1), _row(2, "FWD", 1, goals=0)],
        understat=[
            _ust(1, 1, xg=0.0),
            _ust(2, 1, xg=1.0),
        ],
    )
    frame = _predict(store, xg_blend=0.5, shrinkage=0)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    # rates: p1 = 0.5*0 + 0.5*1 = 0.5; p2 = 0.5*1 + 0.5*0 = 0.5
    assert weights[1] == pytest.approx(0.5)
    assert weights[2] == pytest.approx(0.5)


def test_penalty_miss_still_boosts_goals(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, pens_missed=1), _row(2, "FWD", 1)],
        understat=[_ust(1, 1, xg=0.0), _ust(2, 1, xg=0.0)],
    )
    frame = _predict(store, xg_blend=1.0)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[1] == pytest.approx(1.0)
    assert weights[2] == pytest.approx(0.0)


def test_penalties_order_one_boosts_without_a_miss(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1), _row(2, "FWD", 1)],
        understat=[_ust(1, 1, xg=0.0), _ust(2, 1, xg=0.0)],
        status=[_status(1, order=1), _status(2, order=2)],
    )
    frame = _predict(store, xg_blend=1.0)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[1] == pytest.approx(1.0)
    assert weights[2] == pytest.approx(0.0)


def test_penalties_order_gates_miss_on_xg(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, pens_missed=1), _row(2, "FWD", 1, pens_missed=1)],
        understat=[_ust(1, 1, xg=0.0), _ust(2, 1, xg=0.0)],
        status=[_status(1, order=2), _status(2, order=1)],
    )
    frame = _predict(store, xg_blend=1.0)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[2] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(0.0)


def test_use_penalties_order_false_ignores_order_on_xg(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1), _row(2, "FWD", 1, pens_missed=1)],
        understat=[_ust(1, 1, xg=0.0), _ust(2, 1, xg=0.0)],
        status=[_status(1, order=1), _status(2, order=2)],
    )
    with_frame = _predict(store, xg_blend=1.0)
    without_frame = _predict(store, xg_blend=1.0, use_penalties_order=False)
    with_order = dict(
        zip(
            with_frame["player_key"].to_list(),
            with_frame["goal_weight"].to_list(),
            strict=True,
        )
    )
    without = dict(
        zip(
            without_frame["player_key"].to_list(),
            without_frame["goal_weight"].to_list(),
            strict=True,
        )
    )
    assert with_order[1] == pytest.approx(1.0)
    assert without[2] == pytest.approx(1.0)


def test_rejects_non_bool_use_penalties_order_on_xg() -> None:
    with pytest.raises(ValueError, match="use_penalties_order"):
        InvolvementXg(_xg_spec(use_penalties_order="no"))


def test_set_piece_order_boosts_goal_weight(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "MID", 1), _row(2, "MID", 1)],
        understat=[_ust(1, 1, xg=0.0), _ust(2, 1, xg=0.0)],
        status=[
            _status(1, corners_order=1),
            _status(2, freekick_order=2),
        ],
    )
    frame = _predict(
        store, xg_blend=1.0, use_set_piece_orders=True, set_piece_bonus=0.5
    )
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[1] == pytest.approx(1.0)
    assert weights[2] == pytest.approx(0.0)


def test_set_piece_orders_default_off(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "MID", 1), _row(2, "MID", 1)],
        understat=[_ust(1, 1, xg=0.0), _ust(2, 1, xg=0.0)],
        status=[_status(1, corners_order=1), _status(2)],
    )
    frame = _predict(store, xg_blend=1.0)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[1] == pytest.approx(0.5)
    assert weights[2] == pytest.approx(0.5)


def test_penalty_event_skips_rate_bump_and_exposes_sim_knobs(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1), _row(2, "FWD", 1)],
        understat=[_ust(1, 1, xg=0.0), _ust(2, 1, xg=0.0)],
        status=[_status(1, order=1), _status(2, order=2)],
    )
    view = PITData(store).view(GWKey(_SEASON, 3))
    model = InvolvementXg(_xg_spec(xg_blend=1.0, use_penalty_event=True, p_penalty=0.2))
    model.fit(view)
    frame = model.predict(view, _ASK)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[1] == pytest.approx(0.5)
    assert weights[2] == pytest.approx(0.5)
    assert model.p_penalty == pytest.approx(0.2)
    assert model.penalty_taker_keys == {1}


def test_nopens_xg_and_layered_specs_load() -> None:
    specs = load_model_specs()
    assert specs["involvement_xg_nopens_v1"].params["use_penalties_order"] is False
    assert (
        specs["dc_layered_nopens_v1"]
        .components["involvement"]
        .params["use_penalties_order"]
        is False
    )
    shares = specs["dc_layered_shares_v2"].components["involvement"]
    assert shares.kind == "involvement_shares"
    assert shares.name == "involvement_shares_v1"
    assert (
        specs["dc_layered_xg_blend_1_v1"].components["involvement"].name
        == "involvement_xg_blend_1_v1"
    )
    assert (
        specs["dc_layered_xg_blend_1_v1"].components["involvement"].params["xg_blend"]
        == 1.0
    )
    assert (
        specs["dc_layered_xg_blend_05_v1"].components["involvement"].params["xg_blend"]
        == 0.5
    )
    assert (
        specs["dc_layered_setpieces_v1"]
        .components["involvement"]
        .params["use_set_piece_orders"]
        is True
    )
    assert (
        specs["dc_layered_penalty_event_v1"]
        .components["involvement"]
        .params["use_penalty_event"]
        is True
    )


def test_sim_params_come_from_history(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, goals=2, assists=1, own_goals=0),
            _row(2, "DEF", 1, goals=0, assists=0, own_goals=1),
        ],
        understat=[],
    )
    view = PITData(store).view(GWKey(_SEASON, 3))
    model = InvolvementXg(_xg_spec())
    model.fit(view)
    # own / (goals + own) = 1/3 → weight = (1/3)/(2/3) = 0.5
    assert model.own_goal_weight == pytest.approx(0.5)
    assert model.p_assist == pytest.approx(0.5)


def test_layered_model_picks_up_fitted_sim_params(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, goals=2, assists=1),
            _row(2, "DEF", 1, own_goals=1),
        ],
        understat=[],
    )
    view = PITData(store).view(GWKey(_SEASON, 3))
    involvement = InvolvementXg(_xg_spec())
    involvement.fit(view)
    base = load_model_specs()["dc_layered_v1"]
    involvement_spec = load_model_specs()["involvement_xg_v1"]
    spec = base.model_copy(
        update={
            "params": {"n_sims": 50, "own_goal_weight": 0.05, "p_assist": 0.75},
            "components": {**base.components, "involvement": involvement_spec},
        }
    )
    model = CompositePredictor(spec)
    model._involvement = involvement
    _apply_involvement_sim_params(model)
    assert model._own_goal == pytest.approx(0.5)
    assert model._p_assist == pytest.approx(0.5)
    model._fitted = True
    artifact = tmp_path / "artifact"
    model.save(artifact)
    loaded = CompositePredictor.load(artifact, spec)
    assert loaded._own_goal == pytest.approx(0.5)
    assert loaded._p_assist == pytest.approx(0.5)


def test_xg_params_are_checked() -> None:
    with pytest.raises(ValueError, match="window"):
        InvolvementXg(_xg_spec(window=0))
    with pytest.raises(ValueError, match="xg_blend"):
        InvolvementXg(_xg_spec(xg_blend=1.5))
    with pytest.raises(ValueError, match="shrinkage"):
        InvolvementXg(_xg_spec(shrinkage=-1))
    with pytest.raises(ValueError, match="penalty_bonus"):
        InvolvementXg(_xg_spec(penalty_bonus=-0.1))
    with pytest.raises(ValueError, match="use_set_piece_orders"):
        InvolvementXg(_xg_spec(use_set_piece_orders="yes"))
    with pytest.raises(ValueError, match="use_penalty_event"):
        InvolvementXg(_xg_spec(use_penalty_event="yes"))
    with pytest.raises(ValueError, match="p_penalty"):
        InvolvementXg(_xg_spec(p_penalty=1.5))


def test_rejects_predict_before_fit(tmp_path: Path) -> None:
    store = _store(tmp_path, fpl=[_row(1, "FWD", 1)], understat=[])
    view = PITData(store).view(GWKey(_SEASON, 3))
    model = InvolvementXg(_xg_spec())
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(view, _ASK)
    model.fit(view)
    with pytest.raises(ValueError, match="fixture_id"):
        model.predict(view, pl.DataFrame({"player_key": [1]}))
    assert model.predict(view, _ASK.clear()).is_empty()


def test_understat_only_player_uses_xg_rate(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, goals=0, minutes=0),
            _row(2, "FWD", 1, goals=0, minutes=0),
        ],
        understat=[_ust(1, 1, xg=2.0), _ust(2, 1, xg=0.0)],
    )
    # Zero-minute FPL rows still create history; wipe stats so rates come from xG.
    store.path("player_fixture_stats").unlink()
    frame = _predict(store, xg_blend=0.7)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[1] == pytest.approx(1.0)
    assert weights[2] == pytest.approx(0.0)


def test_restaged_understat_row_counts_once_and_latest_wins(tmp_path: Path) -> None:
    """C2 regression: a restaged Understat match row replaces the earlier copy.

    Before the fix both copies were summed, so player 1 had xG 1.0 + 2.0 over
    two nineties (rate 1.5, weight 1.5 / 3.5) instead of the corrected 2.0.
    """
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1), _row(2, "FWD", 1)],
        understat=[_ust(1, 1, xg=1.0), _ust(2, 1, xg=2.0)],
    )
    corrected = store.read("understat_player_matches").filter(pl.col("player_key") == 1)
    store.write(
        "understat_player_matches",
        corrected.with_columns(
            pl.lit(2.0).alias("xg"),
            pl.col("available_at") + timedelta(hours=1),
        ),
    )
    assert store.read("understat_player_matches").height == 3
    frame = _predict(store, xg_blend=1.0, shrinkage=0)
    weights = dict(
        zip(frame["player_key"].to_list(), frame["goal_weight"].to_list(), strict=True)
    )
    assert weights[1] == pytest.approx(0.5)
    assert weights[2] == pytest.approx(0.5)


def test_all_own_goals_set_unit_weight(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "DEF", 1, goals=0, own_goals=2)],
        understat=[],
    )
    view = PITData(store).view(GWKey(_SEASON, 3))
    model = InvolvementXg(_xg_spec())
    model.fit(view)
    assert model.own_goal_weight == pytest.approx(1.0)
    assert model.p_assist == pytest.approx(0.75)


def test_zero_minute_understat_skips_position_prior(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        fpl=[_row(1, "FWD", 1, goals=1), _row(2, "FWD", 1, goals=0)],
        understat=[
            _ust(1, 1, xg=0.5, minutes=0),
            _ust(2, 1, xg=0.5, minutes=0),
        ],
    )
    frame = _predict(store, xg_blend=1.0, shrinkage=0)
    # Both have zero minutes in Understat → rates 0; FPL unused at blend 1.
    assert frame["goal_weight"].to_list() == pytest.approx([0.5, 0.5])


def test_blend_rate_edges() -> None:
    assert _blend_rate(None, None, 0.7) == 0.0
    assert _blend_rate(1.0, None, 0.7) == 1.0
    assert _blend_rate(None, 2.0, 0.7) == 2.0


def test_rate_helpers_handle_empty_frames(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    store.write(
        "gameweeks",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON],
                    "gw": [3],
                    "deadline_time": [_deadline(3)],
                    "finished": [False],
                    "data_checked": [False],
                    "available_at": [_START],
                    "source": ["fpl_api"],
                }
            )
        ),
    )
    view = PITData(store).view(GWKey(_SEASON, 3))
    assert current_teams(view).is_empty()
    blank = pl.DataFrame(
        {
            "minutes": [0],
            "position": ["FWD"],
            "goals_scored": [0],
            "assists": [0],
        }
    )
    assert position_goal_assist_rates(blank) == {}


def _predict(store: DataStore, **params: object) -> pl.DataFrame:
    view = PITData(store).view(GWKey(_SEASON, 3))
    model = InvolvementXg(_xg_spec(**params))
    model.fit(view)
    return model.predict(view, _ASK)


def _row(
    player: int,
    position: str,
    team: int,
    *,
    gw: int = 1,
    minutes: int = 90,
    goals: int = 0,
    assists: int = 0,
    pens_missed: int = 0,
    own_goals: int = 0,
    expected_goals: float | None = None,
    expected_assists: float | None = None,
) -> dict[str, object]:
    return {
        "player": player,
        "position": position,
        "team": team,
        "gw": gw,
        "minutes": minutes,
        "goals": goals,
        "assists": assists,
        "pens_missed": pens_missed,
        "own_goals": own_goals,
        "expected_goals": expected_goals,
        "expected_assists": expected_assists,
    }


def _ust(
    player: int,
    team: int,
    *,
    match_id: int = 1,
    xg: float = 0.0,
    xa: float = 0.0,
    minutes: int = 90,
) -> dict[str, object]:
    return {
        "player": player,
        "team": team,
        "match_id": match_id,
        "xg": xg,
        "xa": xa,
        "minutes": minutes,
    }


def _status(
    player: int,
    *,
    order: int | None = None,
    corners_order: int | None = None,
    freekick_order: int | None = None,
) -> dict[str, object]:
    return {
        "player": player,
        "order": order,
        "corners_order": corners_order,
        "freekick_order": freekick_order,
    }


def _store(
    root: Path,
    *,
    fpl: list[dict[str, object]],
    understat: list[dict[str, object]],
    status: list[dict[str, object]] | None = None,
) -> DataStore:
    store = DataStore(root)
    players = list({(row["player"], row["position"], row["team"]) for row in fpl})
    store.write(
        "players",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON] * len(players),
                    "player_key": [player for player, _, _ in players],
                    "element_id": [player for player, _, _ in players],
                    "team_key": [team for _, _, team in players],
                    "position": [position for _, position, _ in players],
                    "web_name": [str(player) for player, _, _ in players],
                    "available_at": [_START] * len(players),
                    "source": ["fpl_api"] * len(players),
                }
            )
        ),
    )
    store.write(
        "gameweeks",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON] * 3,
                    "gw": [1, 2, 3],
                    "deadline_time": [_deadline(gw) for gw in (1, 2, 3)],
                    "finished": [True, True, False],
                    "data_checked": [True, True, False],
                    "available_at": [_START] * 3,
                    "source": ["fpl_api"] * 3,
                }
            )
        ),
    )
    when = [_kick(int(row["gw"])) + timedelta(hours=3) for row in fpl]
    store.write(
        "player_fixture_stats",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON] * len(fpl),
                    "gw": [row["gw"] for row in fpl],
                    "player_key": [row["player"] for row in fpl],
                    "fixture_id": [row["gw"] for row in fpl],
                    "minutes": [row["minutes"] for row in fpl],
                    "total_points": [0] * len(fpl),
                    "goals_scored": [row["goals"] for row in fpl],
                    "assists": [row["assists"] for row in fpl],
                    "clean_sheets": [0] * len(fpl),
                    "goals_conceded": [0] * len(fpl),
                    "saves": [0] * len(fpl),
                    "bonus": [0] * len(fpl),
                    "yellow_cards": [0] * len(fpl),
                    "red_cards": [0] * len(fpl),
                    "own_goals": [row["own_goals"] for row in fpl],
                    "penalties_saved": [0] * len(fpl),
                    "penalties_missed": [row["pens_missed"] for row in fpl],
                    "starts": [1] * len(fpl),
                    "expected_goals": [row["expected_goals"] for row in fpl],
                    "expected_assists": [row["expected_assists"] for row in fpl],
                    "available_at": when,
                    "source": ["fpl_api"] * len(fpl),
                }
            )
        ),
    )
    if understat:
        store.write(
            "understat_player_matches",
            _utc(
                pl.DataFrame(
                    {
                        "season": [_SEASON] * len(understat),
                        "match_id": [row["match_id"] for row in understat],
                        "understat_player_id": [row["player"] for row in understat],
                        "player_key": [row["player"] for row in understat],
                        "team_key": [row["team"] for row in understat],
                        "xg": [row["xg"] for row in understat],
                        "xa": [row["xa"] for row in understat],
                        "shots": [0] * len(understat),
                        "key_passes": [0] * len(understat),
                        "xg_chain": [0.0] * len(understat),
                        "xg_buildup": [0.0] * len(understat),
                        "minutes": [row["minutes"] for row in understat],
                        "available_at": [
                            _kick(1) + timedelta(hours=3) for _ in understat
                        ],
                        "source": ["understat"] * len(understat),
                    }
                )
            ),
        )
    if status is not None:
        store.write(
            "player_status",
            _utc(
                pl.DataFrame(
                    {
                        "season": [_SEASON] * len(status),
                        "player_key": [row["player"] for row in status],
                        "status": ["a"] * len(status),
                        "news": [""] * len(status),
                        "price": [100] * len(status),
                        "ep_next": [4.0] * len(status),
                        "chance_of_playing": [100.0] * len(status),
                        "penalties_order": [row["order"] for row in status],
                        "corners_and_indirect_freekicks_order": [
                            row.get("corners_order") for row in status
                        ],
                        "direct_freekicks_order": [
                            row.get("freekick_order") for row in status
                        ],
                        "available_at": [_START] * len(status),
                        "source": ["fpl_api"] * len(status),
                    }
                )
            ),
        )
    return store


def _kick(gw: int) -> datetime:
    return datetime(2024, 8, 10, 15, tzinfo=UTC) + timedelta(days=7 * (gw - 1))


def _deadline(gw: int) -> datetime:
    return _kick(gw) - timedelta(hours=21)


def _utc(frame: pl.DataFrame) -> pl.DataFrame:
    columns = [
        pl.col(name).cast(pl.Datetime("us", "UTC"))
        for name, dtype in frame.schema.items()
        if isinstance(dtype, pl.Datetime)
    ]
    return frame.with_columns(columns) if columns else frame


def _two_team_store(root: Path) -> DataStore:
    """Team 1 lists a taker (1) and a non-taker with an old miss (2).

    Team 2 has no ``penalties_order`` at all (vaastav-like), and player 3
    missed a penalty there.
    """
    return _store(
        root,
        fpl=[
            _row(1, "FWD", 1),
            _row(2, "FWD", 1, pens_missed=1),
            _row(3, "FWD", 2, pens_missed=1),
            _row(4, "FWD", 2),
        ],
        understat=[_ust(p, t, xg=0.0) for p, t in ((1, 1), (2, 1), (3, 2), (4, 2))],
        status=[_status(1, order=1), _status(2), _status(3), _status(4)],
    )


def test_miss_fallback_scope_skips_listed_non_takers(tmp_path: Path) -> None:
    from fplt.models.components.involvement.rates import (
        appearance_history,
        penalty_takers,
    )

    view = PITData(_two_team_store(tmp_path)).view(GWKey(_SEASON, 3))
    history = appearance_history(view)
    # v1: a null order anywhere falls back to the miss (#612 bug).
    assert penalty_takers(view, history) == {1, 2, 3}
    # Scoped: team 1 has an order list, so player 2's null means "not a taker";
    # team 2 has none, so player 3 keeps the miss fallback.
    assert penalty_takers(view, history, miss_fallback="unordered_teams") == {1, 3}
    # use_penalties_order=False ignores the scope (miss-only control).
    assert penalty_takers(
        view, history, use_penalties_order=False, miss_fallback="unordered_teams"
    ) == {2, 3}


def test_players_on_ordered_teams_edge_cases(tmp_path: Path) -> None:
    from fplt.models.components.involvement.rates import _players_on_ordered_teams

    view = PITData(_two_team_store(tmp_path)).view(GWKey(_SEASON, 3))
    assert _players_on_ordered_teams(view, "penalties_order") == {1, 2}
    assert _players_on_ordered_teams(view, "not_a_column") == set()
    bare = _store(
        tmp_path / "bare",
        fpl=[_row(1, "FWD", 1, pens_missed=1)],
        understat=[_ust(1, 1)],
    )
    bare_view = PITData(bare).view(GWKey(_SEASON, 3))
    assert _players_on_ordered_teams(bare_view, "penalties_order") == set()


def test_involvement_xg_v2_drops_bonus_for_listed_non_takers(tmp_path: Path) -> None:
    from fplt.models.components.involvement.xg import InvolvementXgV2

    store = _two_team_store(tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 3))
    v1 = InvolvementXg(_xg_spec())
    v2 = InvolvementXgV2(
        ModelSpec(
            name="involvement_xg_v2", kind="involvement_xg_v2", params=_xg_spec().params
        )
    )
    for model in (v1, v2):
        model.fit(view)
    assert v1.penalty_taker_keys == {1, 2, 3}
    assert v2.penalty_taker_keys == {1, 3}
    v1_w = dict(v1.predict(view, _ASK).select("player_key", "goal_weight").iter_rows())
    v2_w = dict(v2.predict(view, _ASK).select("player_key", "goal_weight").iter_rows())
    # Zero xG: v1 splits team 1's goals between both "takers"; v2 gives all to 1.
    assert v1_w[1] == pytest.approx(0.5)
    assert v1_w[2] == pytest.approx(0.5)
    assert v2_w[1] == pytest.approx(1.0)
    assert v2_w[2] == pytest.approx(0.0)


def test_involvement_xg_v2_params_and_registry() -> None:
    from fplt.models.components.involvement.xg import InvolvementXgV2

    assert get_component("involvement_xg_v2") is InvolvementXgV2
    assert InvolvementXg(_xg_spec())._miss_fallback == "any_null"
    v2_spec = ModelSpec(name="v2", kind="involvement_xg_v2", params=_xg_spec().params)
    assert InvolvementXgV2(v2_spec)._miss_fallback == "unordered_teams"
    legacy = ModelSpec(
        name="v2",
        kind="involvement_xg_v2",
        params={**_xg_spec().params, "penalty_miss_fallback": "any_null"},
    )
    assert InvolvementXgV2(legacy)._miss_fallback == "any_null"
    with pytest.raises(ValueError, match="penalty_miss_fallback"):
        InvolvementXgV2(
            ModelSpec(
                name="v2",
                kind="involvement_xg_v2",
                params={**_xg_spec().params, "penalty_miss_fallback": "sometimes"},
            )
        )
    # v1 rejects the v2-only knob, so released v1 specs cannot drift into it.
    with pytest.raises(ValueError, match="penalty_miss_fallback"):
        InvolvementXg(_xg_spec(penalty_miss_fallback="unordered_teams"))
    specs = load_model_specs()
    fork = specs["dc_layered_pen_fallback_v1"].components["involvement"]
    assert fork.kind == "involvement_xg_v2"
    assert fork.params["penalty_miss_fallback"] == "unordered_teams"
    assert specs["involvement_xg_v2"].kind == "involvement_xg_v2"

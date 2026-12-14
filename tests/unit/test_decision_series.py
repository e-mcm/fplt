"""Per-GW decision series rows feeding ``decide_experiment`` stage 2."""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from fplt.backtest import decision_series
from fplt.backtest.decision_series import (
    attach_outcomes,
    gw_net_points,
    per_unit_decision_rows,
    simulate_arm_gw_nets,
)
from fplt.models.spec import ModelSpec
from fplt.optimise.actuals_guard import MissingRealisedPointsError
from fplt.schemas.experiment_results import PerUnitDiffSchema
from tests.builders import nominal_window

_POSITIONS = [
    "GK",
    "DEF",
    "DEF",
    "DEF",
    "MID",
    "MID",
    "MID",
    "MID",
    "FWD",
    "FWD",
    "FWD",
]


def _decisions(
    model_id: str, pts_by_gw: dict[int, int], hit: float = 0.0
) -> pl.DataFrame:
    """Eleven starters scoring ``pts`` each per GW; player 1 captains (x2)."""
    rows = [
        {
            "model_id": model_id,
            "season": "2024-25",
            "gw": gw,
            "player_key": i + 1,
            "position": position,
            "in_xi": True,
            "captain": i == 0,
            "vice": i == 1,
            "actual_pts": pts,
            "actual_minutes": 90,
            "hit": hit,
        }
        for gw, pts in pts_by_gw.items()
        for i, position in enumerate(_POSITIONS)
    ]
    return pl.DataFrame(rows)


def test_gw_net_points_scores_each_gameweek_with_captain_and_hit() -> None:
    nets = gw_net_points(_decisions("m", {3: 2, 1: 1}, hit=4.0))
    # 11 starters x pts + captain extra (pts) - hit
    assert nets.to_dicts() == [
        {"gw": 1, "net_points": 12 - 4},
        {"gw": 3, "net_points": 24 - 4},
    ]


def test_gw_net_points_empty_input_gives_empty_typed_frame() -> None:
    populated = _decisions("m", {1: 1})
    nets = gw_net_points(populated.clear())
    assert nets.is_empty()
    assert nets.columns == ["gw", "net_points"]


def test_gw_net_points_rejects_mixed_models() -> None:
    mixed = pl.concat([_decisions("a", {1: 1}), _decisions("b", {1: 1})])
    with pytest.raises(ValueError, match="exactly one model_id"):
        gw_net_points(mixed)


def test_per_unit_rows_are_treatment_minus_control_on_shared_gws() -> None:
    treatment = gw_net_points(_decisions("t", {1: 2, 2: 3, 4: 1}))
    control = gw_net_points(_decisions("c", {1: 1, 2: 3, 3: 5}))
    rows = per_unit_decision_rows(
        treatment_arm="arm1",
        control_arm="control",
        window="primary",
        season="2024-25",
        treatment=treatment,
        control=control,
    )
    PerUnitDiffSchema.validate(rows)
    assert rows["unit_gw"].to_list() == [1, 2]
    assert rows["diff"].to_list() == [12.0, 0.0]
    assert set(rows["stage"]) == {"decision"}
    assert set(rows["metric"]) == {"season_points"}
    assert set(rows["window"]) == {"primary"}
    assert rows["player_key"].null_count() == 2


def test_per_unit_rows_rejects_unknown_window() -> None:
    empty = gw_net_points(_decisions("m", {1: 1}).clear())
    with pytest.raises(ValueError, match="window must be"):
        per_unit_decision_rows(
            treatment_arm="a",
            control_arm="control",
            window="confirm",
            season="2024-25",
            treatment=empty,
            control=empty,
        )


def _ledger() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "target_season": ["2024-25"] * 3,
            "target_gw": [1, 1, 2],
            "player_key": [1, 2, 1],
            "fixture_id": [10, 10, 11],
            "xpts": [3.0, 4.0, 5.0],
            "actual_pts": pl.Series([None] * 3, dtype=pl.Int64),
            "actual_minutes": pl.Series([None] * 3, dtype=pl.Int64),
        }
    )


def _outcomes(rows: list[tuple[int, int, int, int, int, int]]) -> pl.DataFrame:
    when = datetime(2024, 8, 20, tzinfo=UTC)
    return pl.DataFrame(
        [
            {
                "season": "2024-25",
                "gw": gw,
                "fixture_id": fid,
                "player_key": pk,
                "pts": pts,
                "minutes": mins,
                "available_at": when.replace(day=day),
            }
            for gw, fid, pk, pts, mins, day in rows
        ]
    )


def test_attach_outcomes_fills_actuals_and_keeps_newest_row() -> None:
    outcomes = _outcomes(
        [(1, 10, 1, 2, 60, 20), (1, 10, 1, 9, 90, 21), (2, 11, 1, 1, 5, 20)]
    )
    out = attach_outcomes(_ledger(), outcomes)
    assert out.columns == _ledger().columns
    assert out["actual_pts"].to_list() == [9, None, 1]
    assert out["actual_minutes"].to_list() == [90, None, 5]


def test_attach_outcomes_empty_outcomes_returns_predictions_unchanged() -> None:
    ledger = _ledger()
    assert attach_outcomes(ledger, _outcomes([]).clear()).equals(ledger)


def _spec() -> ModelSpec:
    return ModelSpec(name="m", kind="rolling_mean", params={}, seed=1)


def _patch_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seen: dict[str, Any]
) -> None:
    spec = _spec()
    ledger = _ledger().with_columns(
        pl.lit(spec.model_id).alias("model_id"),
        pl.lit("2024-25").alias("as_of_season"),
        pl.col("target_gw").alias("as_of_gw"),
        pl.lit(1).alias("horizon"),
    )

    def fake_produce(*args: object, **kwargs: object) -> SimpleNamespace:
        seen["produce"] = (args, kwargs)
        return SimpleNamespace(frame=ledger)

    class _Store:
        def __init__(self, _root: Path) -> None: ...

        def read(self, name: str) -> pl.DataFrame:
            if name == "fixtures":  # no fixtures: every horizon target is blank
                return pl.DataFrame(schema={"season": pl.Utf8, "gw": pl.Int64})
            if name == "player_fixture_stats":
                return seen.get("stats", pl.DataFrame())
            return _outcomes([(1, 10, 1, 2, 90, 20), (2, 11, 1, 3, 90, 20)])

    monkeypatch.setattr(decision_series, "produce_ledger", fake_produce)
    monkeypatch.setattr(decision_series, "DataStore", _Store)
    monkeypatch.setattr(
        decision_series,
        "PITData",
        lambda _s: SimpleNamespace(view=lambda k: k, window=nominal_window),
    )
    monkeypatch.setattr(
        decision_series,
        "candidates_as_of",
        lambda key: pl.DataFrame({"player_key": [1], "marker": [key.gw]}),
    )

    def fake_sim(
        cands: pl.DataFrame,
        preds: pl.DataFrame,
        acts: pl.DataFrame,
        state: Any,
        **kw: Any,
    ) -> pl.DataFrame:
        seen["sim"] = (cands, preds, acts, state, kw)
        return _decisions(kw["model_id"], {1: 1, 2: 2})

    monkeypatch.setattr(decision_series, "simulate_decisions", fake_sim)


def test_simulate_arm_gw_nets_wires_ledger_outcomes_and_draft(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}
    _patch_pipeline(monkeypatch, tmp_path, seen)
    nets = simulate_arm_gw_nets(tmp_path, _spec(), "2024-25", 1, 2, 3, eval_seed=7)
    _args, kwargs = seen["produce"]
    assert kwargs["mode"] == "walk_forward"
    assert kwargs["steps"] == 3
    assert kwargs["eval_seed"] == 7
    assert (kwargs["test_from_gw"], kwargs["test_to_gw"]) == (1, 2)
    cands, preds, acts, state, sim_kw = seen["sim"]
    assert sorted(cands["gw"].to_list()) == [1, 2]
    assert preds.height == 3
    assert acts.sort("gw")["actual_pts"].to_list() == [2, 3]
    assert state.owned == []
    assert state.bank == 1000
    assert state.free_transfers == 1
    assert sim_kw["gameweeks"] == [1, 2]
    assert sim_kw["horizon"] == 3
    assert "chip_arm" not in sim_kw  # chips-off default
    assert nets["gw"].to_list() == [1, 2]
    assert nets["net_points"].to_list() == [12, 24]


def test_simulate_arm_gw_nets_without_scored_actuals_is_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}
    _patch_pipeline(monkeypatch, tmp_path, seen)
    monkeypatch.setattr(
        decision_series,
        "produce_ledger",
        lambda *a, **k: SimpleNamespace(frame=_ledger().head(0)),
    )
    nets = simulate_arm_gw_nets(tmp_path, _spec(), "2024-25", 1, 2, 3)
    assert nets.is_empty()
    assert "sim" not in seen


def test_simulate_arm_gw_nets_refuses_a_played_fixture_without_points(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression (``meaning``): player 2 played GW1 fixture 12, forecast 10.

    The outcomes join finds nothing for him, so the arm's net points used to
    be scored with his appearance as missing and no error.
    """
    stats = _outcomes([(1, 10, 1, 2, 90, 20), (1, 12, 2, 6, 90, 20)])
    seen: dict[str, Any] = {"stats": stats}
    _patch_pipeline(monkeypatch, tmp_path, seen)
    with pytest.raises(
        MissingRealisedPointsError, match=r"GW1: .*2 \(played fixture 12"
    ):
        simulate_arm_gw_nets(tmp_path, _spec(), "2024-25", 1, 2, 3)
    assert "sim" not in seen
    # The same appearance staged against the forecast fixture passes.
    seen["stats"] = _outcomes([(1, 10, 1, 2, 90, 20), (2, 11, 1, 3, 90, 20)])
    assert simulate_arm_gw_nets(tmp_path, _spec(), "2024-25", 1, 2, 3).height == 2


def _event_ledger() -> pl.DataFrame:
    """Two players, one fixture, with every ledger actual column null."""
    nulls = pl.Series([None, None], dtype=pl.Int64)
    return pl.DataFrame(
        {
            "model_id": ["m", "m"],
            "horizon": [1, 1],
            "target_season": ["2024-25", "2024-25"],
            "target_gw": [1, 1],
            "player_key": [1, 2],
            "fixture_id": [10, 10],
            "xpts": [3.0, 4.0],
            "p_goal": [0.4, 0.1],
            "actual_pts": nulls,
            "actual_minutes": nulls,
            "actual_goals": nulls,
            "actual_assists": nulls,
            "actual_cs": nulls,
        }
    )


def _event_outcomes() -> pl.DataFrame:
    return _outcomes([(1, 10, 1, 8, 90, 20), (1, 10, 2, 2, 90, 20)]).with_columns(
        pl.Series("goals", [1, 0]),
        pl.Series("assists", [0, 1]),
        pl.Series("clean_sheets", [1, 1]),
    )


def test_attach_outcomes_fills_goal_assist_cs_actuals() -> None:
    """Regression: only pts / minutes were filled, so goal gates had no series."""
    out = attach_outcomes(_event_ledger(), _event_outcomes())
    assert out.columns == _event_ledger().columns
    assert out["actual_goals"].to_list() == [1, 0]
    assert out["actual_assists"].to_list() == [0, 1]
    assert out["actual_cs"].to_list() == [1, 1]
    assert out["actual_pts"].to_list() == [8, 2]


def test_attach_outcomes_gives_log_goal_gate_a_paired_series() -> None:
    from fplt.backtest.eval_gate import gate_series

    frames = []
    for gw in (1, 2):
        ledger = _event_ledger().with_columns(pl.lit(gw).alias("target_gw"))
        outcomes = _event_outcomes().with_columns(pl.lit(gw).alias("gw"))
        scored = attach_outcomes(ledger, outcomes)
        frames.append(scored.with_columns(pl.lit("control").alias("model_id")))
        frames.append(
            scored.with_columns(
                pl.lit("treatment").alias("model_id"), pl.lit(0.5).alias("p_goal")
            )
        )
    series = gate_series(
        pl.concat(frames),
        control_id="control",
        treatment_id="treatment",
        metrics=["log_goal"],
    )
    assert len(series["log_goal"]) == 2

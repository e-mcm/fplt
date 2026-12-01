"""Plan-report depth prefers stored predict-run components (no model artifact)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import polars as pl
import pytest

from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.predictions import empty_predictions
from fplt.models.spec import load_model_specs
from fplt.optimise import decisions, explain
from fplt.optimise.component_tables import build_run_component_tables
from fplt.optimise.explain import (
    DecisionExplain,
    _plan_why_markdown,
    load_plan_stored_depth,
)
from fplt.schemas.explain import TRANSFER_DELTA_COLUMNS
from fplt.scoring.rules import Rules
from fplt.store.runs import write_predict_run
from fplt.types import GWKey
from tests.builders import build_league
from tests.unit.test_component_tables import _parts

_SEASON = "2024-25"
_AS_OF = GWKey(_SEASON, 2)
_MODEL = "rolling_mean_v1"


def _write_run(tmp_path):
    """Predict run with stored components; no model artifact is ever written."""
    store = build_league(DataStore(tmp_path))
    view = PITData(store).view(_AS_OF)
    spec = load_model_specs()[_MODEL]

    def _builder(run_id: str):
        return build_run_component_tables(
            view,
            parts=_parts(home=2, away=1),
            horizon=[_AS_OF],
            run_id=run_id,
            as_of=_AS_OF,
            deadline_utc=store.deadline(_AS_OF),
        )

    write_predict_run(
        tmp_path,
        spec=spec,
        as_of=_AS_OF,
        deadline_utc=store.deadline(_AS_OF),
        horizon=1,
        frame=empty_predictions(),
        components_for_run_id=_builder,
    )
    return view, spec


def _decision() -> DecisionExplain:
    transfers = pl.DataFrame(
        [
            {
                "player_key_out": 100,
                "player_key_in": 200,
                "position_out": "MID",
                "position_in": "FWD",
                "xpts_out": 3.0,
                "xpts_in": 5.0,
                "delta_xpts": 2.0,
                "price_out": 50,
                "price_in": 70,
                "delta_price": 20,
            }
        ],
        schema=TRANSFER_DELTA_COLUMNS,
    )
    return DecisionExplain(
        transfers=transfers,
        baseline_xi_xpts=10.0,
        planned_xi_xpts=12.0,
        hit=0.0,
        free_transfers_before=1,
        free_transfers_after=1,
        transfers_count=1,
        net_delta=2.0,
        constraints=(),
        is_draft=False,
    )


_PREDS = pl.DataFrame(
    {
        "player_key": [100, 200],
        "position": ["MID", "FWD"],
        "target_gw": [2, 2],
        "xpts": [3.0, 5.0],
    }
)


def _why(view, **kwargs) -> str:
    return _plan_why_markdown(
        view=view,
        season=_SEASON,
        gameweek=2,
        predictions=_PREDS,
        rules=Rules.for_season(_SEASON),
        names={100: "Sold", 200: "Bought"},
        parts=None,
        decision=_decision(),
        xi_keys=[200],
        **kwargs,
    )


def test_stored_components_fill_transfer_and_xi_depth(tmp_path) -> None:
    view, _ = _write_run(tmp_path)
    stored = load_plan_stored_depth(
        tmp_path,
        model_name=_MODEL,
        season=_SEASON,
        gameweek=2,
        player_keys=[100, 200],
    )
    assert stored is not None
    text = _why(view, stored_depth=stored)
    assert "from the predict run's stored components" in text
    xi = text.split("#### Starting XI depth")[1]
    row = next(ln for ln in xi.splitlines() if ln.startswith("| Bought"))
    assert "2.00" in row
    assert "90.00" in row


def test_without_stored_depth_intro_says_unavailable(tmp_path) -> None:
    view, _ = _write_run(tmp_path)
    text = _why(view)
    assert "unavailable" in text
    assert "from the predict run" not in text


def test_parts_intro_when_no_stored_depth(tmp_path) -> None:
    view, _ = _write_run(tmp_path)
    text = _plan_why_markdown(
        view=view,
        season=_SEASON,
        gameweek=2,
        predictions=_PREDS,
        rules=Rules.for_season(_SEASON),
        names=None,
        parts=_parts(),
        decision=None,
        xi_keys=[200],
    )
    assert "layered model artifact" in text


def test_missing_stored_player_falls_back_to_fixture_labels(tmp_path) -> None:
    view, _ = _write_run(tmp_path)
    stored = load_plan_stored_depth(
        tmp_path, model_name=_MODEL, season=_SEASON, gameweek=2, player_keys=[200]
    )
    assert stored is not None
    only_200 = stored.filter(pl.col("player_key") == 200)
    text = _why(view, stored_depth=only_200)
    sold = next(ln for ln in text.splitlines() if ln.startswith("| Sold"))
    assert sold.count("—") >= 4  # numeric columns blank, fixture labels present
    assert "| 2 |" in sold


def test_load_plan_stored_depth_none_without_run(tmp_path, caplog) -> None:
    build_league(DataStore(tmp_path))
    with caplog.at_level(logging.INFO):
        out = load_plan_stored_depth(
            tmp_path, model_name=_MODEL, season=_SEASON, gameweek=2, player_keys=[1]
        )
    assert out is None
    assert "no stored component tables" in caplog.text


def test_load_plan_stored_depth_empty_and_error(tmp_path, monkeypatch, caplog) -> None:
    _write_run(tmp_path)
    with caplog.at_level(logging.WARNING):
        out = load_plan_stored_depth(
            tmp_path,
            model_name=_MODEL,
            season=_SEASON,
            gameweek=2,
            player_keys=[999999],
        )
    assert out is None
    assert "cover none" in caplog.text

    def _boom(*_a, **_k):
        raise RuntimeError("corrupt parquet")

    monkeypatch.setattr(explain, "_depth_from_stored_components", _boom)
    assert (
        load_plan_stored_depth(
            tmp_path, model_name=_MODEL, season=_SEASON, gameweek=2, player_keys=[1]
        )
        is None
    )
    assert "corrupt parquet" in caplog.text


@pytest.mark.parametrize("with_run", [True, False])
def test_with_explain_sections_wires_stored_depth(
    tmp_path, monkeypatch, caplog, with_run
) -> None:
    """Regression: plan path used to pass only ``parts`` (None w/o artifact)."""
    spec = load_model_specs()[_MODEL]
    if with_run:
        _write_run(tmp_path)
    else:
        build_league(DataStore(tmp_path))
    ledger = pl.DataFrame(
        {
            "model_id": [spec.model_id],
            "as_of_season": [_SEASON],
            "as_of_gw": [2],
            "target_season": [_SEASON],
            "target_gw": [2],
        }
    )
    monkeypatch.setattr(decisions, "read_predictions", lambda _d: ledger)
    seen: dict[str, object] = {}

    def _capture(*_a, **kwargs):
        seen.update(kwargs)
        return "EXPLAIN"

    monkeypatch.setattr(explain, "explain_plan_markdown", _capture)
    solved = SimpleNamespace(
        picks=pl.DataFrame(
            {
                "step": [0, 0, 1],
                "player_key": [100, 200, 300],
                "sold": [True, False, False],
            }
        )
    )
    with caplog.at_level(logging.WARNING):
        decisions._with_explain_sections(
            "report",
            solved=solved,  # pyright: ignore[reportArgumentType]
            state=None,  # pyright: ignore[reportArgumentType]
            candidates=pl.DataFrame(),
            data_dir=tmp_path,
            model_id=spec.model_id,
            season=_SEASON,
            gameweek=2,
            names={},
        )
    if with_run:
        stored = seen["stored_depth"]
        assert isinstance(stored, pl.DataFrame)
        assert set(stored["player_key"].to_list()) == {100, 200}  # kept + sold, step 0
        assert seen["parts"] is None
        assert "plan depth unavailable" not in caplog.text
    else:
        assert seen["stored_depth"] is None
        assert "plan depth unavailable" in caplog.text

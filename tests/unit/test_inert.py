"""Inert-lever abort helpers (model review B1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fplt.backtest.equivalence import EquivalenceTolerance
from fplt.backtest.inert import (
    InertCheck,
    InertSpec,
    inert_from_coverage,
    inert_from_frames,
    resolve_inert_settings,
    run_inert_precheck,
    sample_gws,
    walk_forward_spec,
)
from fplt.data.store import DataStore
from fplt.loop.config import LoopConfig
from fplt.models.spec import load_model_specs
from tests.builders import add_declared_sources, build_league

_TOL = EquivalenceTolerance(xpts_abs=1e-6, prob_abs=1e-9)


def _preds(
    xpts: list[float], *, gw: int = 1, p_60: list[float] | None = None
) -> pl.DataFrame:
    n = len(xpts)
    return pl.DataFrame(
        {
            "as_of_season": ["2024-25"] * n,
            "as_of_gw": [gw] * n,
            "target_season": ["2024-25"] * n,
            "target_gw": [gw] * n,
            "player_key": list(range(1, n + 1)),
            "fixture_id": [10] * n,
            "xpts": xpts,
            "xpts_sd": [1.0] * n,
            "p_60": p_60 if p_60 is not None else [0.5] * n,
        }
    )


def test_sample_gws_cases() -> None:
    assert sample_gws(1, 38, 3) == [1, 19, 38]  # round-half-even
    assert sample_gws(1, 38, 1) == [38]
    assert sample_gws(1, 38, 0) == []
    assert sample_gws(5, 7, 10) == [5, 6, 7]
    assert sample_gws(4, 4, 3) == [4]
    assert sample_gws(1, 10, 2) == [1, 10]
    with pytest.raises(ValueError, match="from_gw"):
        sample_gws(10, 1, 3)


@given(
    from_gw=st.integers(min_value=1, max_value=38),
    span=st.integers(min_value=0, max_value=37),
    n=st.integers(min_value=-2, max_value=40),
)
def test_sample_gws_property(from_gw: int, span: int, n: int) -> None:
    to_gw = min(from_gw + span, 38)
    out = sample_gws(from_gw, to_gw, n)
    assert out == sorted(set(out))
    assert all(from_gw <= g <= to_gw for g in out)
    if n <= 0:
        assert out == []
        return
    assert len(out) == min(n, to_gw - from_gw + 1)
    assert to_gw in out
    if n >= 2:
        assert from_gw in out


def test_resolve_inert_settings_defaults_and_overrides() -> None:
    loop = LoopConfig(inert_xpts_abs=1e-5, inert_prob_abs=1e-8, inert_precheck_gws=4)
    base = resolve_inert_settings(None, loop)
    assert base.enabled is True
    assert base.tolerance.xpts_abs == 1e-5
    assert base.tolerance.prob_abs == 1e-8
    assert base.precheck_gws == 4
    custom = resolve_inert_settings(
        InertSpec(enabled=False, xpts_abs=0.0, prob_abs=1e-3, precheck_gws=0), loop
    )
    assert custom.enabled is False
    assert custom.tolerance.xpts_abs == 0.0
    assert custom.tolerance.prob_abs == 1e-3
    assert custom.precheck_gws == 0


def test_inert_spec_rejects_negative_values() -> None:
    with pytest.raises(ValueError, match="greater than or equal"):
        InertSpec(precheck_gws=-1)
    with pytest.raises(ValueError, match="greater than or equal"):
        InertSpec(xpts_abs=-1.0)


def test_inert_from_coverage() -> None:
    assert inert_from_coverage("penalties_order_non_null", 3, 10) is None
    hit = inert_from_coverage("penalties_order_non_null", 0, 120)
    assert hit is not None
    assert hit.inert is True
    assert hit.source == "coverage"
    assert "0/120" in hit.reason
    assert "penalties_order_non_null" in hit.reason


def test_inert_from_frames_identical_and_within_tolerance() -> None:
    control = _preds([1.0, 2.0])
    same = inert_from_frames(
        control, {"t": _preds([1.0, 2.0])}, _TOL, source="full_window"
    )
    assert same.inert is True
    assert same.n_rows == 2
    assert same.max_abs_diff == 0.0
    assert "full window" in same.reason
    near = inert_from_frames(
        control, {"t": _preds([1.0 + 1e-8, 2.0])}, _TOL, source="precheck", gws=[1]
    )
    assert near.inert is True
    assert near.gws == (1,)
    assert near.max_abs_diff is not None
    assert near.max_abs_diff < 1e-6
    assert "sampled GWs [1]" in near.reason


def test_inert_from_frames_differs_on_any_arm() -> None:
    control = _preds([1.0, 2.0])
    check = inert_from_frames(
        control,
        {"a": _preds([1.0, 2.0]), "b": _preds([1.0, 2.0], p_60=[0.5, 0.6])},
        _TOL,
        source="precheck",
    )
    assert check.inert is False
    assert check.reason.startswith("b differs")
    assert check.max_abs_diff == pytest.approx(0.1)


def test_inert_from_frames_unjudgeable_is_not_inert() -> None:
    empty = inert_from_frames(
        pl.DataFrame(), {"t": _preds([1.0])}, _TOL, source="precheck"
    )
    assert empty.inert is False
    assert "no control" in empty.reason
    no_arms = inert_from_frames(_preds([1.0]), {}, _TOL, source="precheck")
    assert no_arms.inert is False
    broken = inert_from_frames(
        _preds([1.0]), {"t": _preds([1.0]).drop("xpts_sd")}, _TOL, source="precheck"
    )
    assert broken.inert is False
    assert "cannot compare t" in broken.reason
    rows = inert_from_frames(
        _preds([1.0]), {"t": _preds([1.0, 2.0])}, _TOL, source="precheck"
    )
    assert rows.inert is False
    other_players = _preds([1.0, 2.0]).with_columns(pl.col("player_key") + 10)
    keys = inert_from_frames(
        _preds([1.0, 2.0]), {"t": other_players}, _TOL, source="precheck"
    )
    assert keys.inert is False  # same count, different players: not inert


def test_inert_check_to_dict() -> None:
    check = InertCheck(
        inert=True,
        source="precheck",
        reason="r",
        n_rows=3,
        max_abs_diff=0.0,
        gws=(1, 2),
    )
    assert check.to_dict() == {
        "inert": True,
        "source": "precheck",
        "reason": "r",
        "n_rows": 3,
        "max_abs_diff": 0.0,
        "gws": [1, 2],
    }


def test_walk_forward_spec_sets_refit_and_window() -> None:
    spec = load_model_specs()["dc_layered_v4"]
    configured = walk_forward_spec(spec, 2)
    assert configured.refit == "every_gw"
    assert configured.train_window.seasons_back == 2
    kept = walk_forward_spec(spec, None)
    assert kept.train_window.seasons_back == spec.train_window.seasons_back


def test_run_inert_precheck_uses_crn_and_sampled_gws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = load_model_specs()
    calls: list[dict[str, Any]] = []

    class _Produced:
        def __init__(self, frame: pl.DataFrame) -> None:
            self.frame = frame

    def fake_produce(data_dir: Path, spec: Any, season: str, **kw: Any) -> _Produced:
        calls.append({"name": spec.name, "season": season, **kw})
        if spec.name == "dc_layered_v2" and kw["test_from_gw"] == 20:
            return _Produced(pl.DataFrame())  # an empty GW is skipped, not fatal
        return _Produced(_preds([1.0, 2.0], gw=kw["test_from_gw"]))

    monkeypatch.setattr("fplt.backtest.inert.produce_ledger", fake_produce)
    check = run_inert_precheck(
        tmp_path,
        specs["dc_layered_v4"],
        {"treatment": specs["dc_layered_v4"]},
        season="2024-25",
        gws=[1, 20],
        seasons_back=3,
        eval_seed=7,
        tolerance=_TOL,
    )
    assert check.inert is True
    assert check.source == "precheck"
    assert check.gws == (1, 20)
    assert {c["eval_seed"] for c in calls} == {7}
    assert {c["mode"] for c in calls} == {"walk_forward"}
    assert [(c["test_from_gw"], c["test_to_gw"]) for c in calls[:2]] == [
        (1, 1),
        (20, 20),
    ]
    assert {c["seasons_back"] for c in calls} == {3}

    calls.clear()
    differs = run_inert_precheck(
        tmp_path,
        specs["dc_layered_v4"],
        {"treatment": specs["dc_layered_v2"]},
        season="2024-25",
        gws=[1, 20],
        seasons_back=None,
        eval_seed=7,
        tolerance=_TOL,
    )
    assert differs.inert is False  # treatment lost GW 20 rows: row-count mismatch

    monkeypatch.setattr(
        "fplt.backtest.inert.produce_ledger", lambda *a, **k: _Produced(pl.DataFrame())
    )
    nothing = run_inert_precheck(
        tmp_path,
        specs["dc_layered_v4"],
        {"treatment": specs["dc_layered_v2"]},
        season="2024-25",
        gws=[1],
        seasons_back=None,
        eval_seed=7,
        tolerance=_TOL,
    )
    assert nothing.inert is False


@pytest.mark.slow
def test_run_inert_precheck_real_models_on_builder_league(tmp_path: Path) -> None:
    """Same spec twice is inert under CRN; a different sim count is not."""
    data_dir = tmp_path / "data"
    add_declared_sources(build_league(DataStore(data_dir)))
    specs = load_model_specs()
    base = specs["dc_layered_v4"]
    control = base.model_copy(update={"params": {**base.params, "n_sims": 400}})
    renamed = control.model_copy(update={"name": "dc_layered_v4_copy"})
    fewer_sims = control.model_copy(
        update={"name": "dc_layered_v4_200", "params": {**base.params, "n_sims": 200}}
    )
    same = run_inert_precheck(
        data_dir,
        control,
        {"treatment": renamed},
        season="2024-25",
        gws=[1],
        seasons_back=None,
        eval_seed=int(control.seed),
        tolerance=_TOL,
    )
    assert same.inert is True, same.reason
    assert same.n_rows > 0
    other = run_inert_precheck(
        data_dir,
        control,
        {"treatment": fewer_sims},
        season="2024-25",
        gws=[1],
        seasons_back=None,
        eval_seed=int(control.seed),
        tolerance=_TOL,
    )
    assert other.inert is False, other.reason

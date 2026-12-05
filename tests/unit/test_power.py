"""Power estimate for promote-eval windows (model review B5)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist, stdev
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

import fplt.store
from fplt.backtest.inert import InertSpec
from fplt.backtest.power import (
    PowerEstimate,
    detectable_effect,
    detectable_effect_control_only,
    format_power,
    guardrail_margin_warning,
    min_effect_warning,
    prior_window_losses,
    window_power_estimate,
)
from fplt.backtest.promote_eval import (
    _window_power,
    execute_promote_eval,
    load_eval_spec,
    plan_promote_eval,
)
from fplt.loop.config import load_loop_config

_Z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)


def test_detectable_effect_matches_the_normal_formula() -> None:
    diffs = [0.01, -0.02, 0.03, 0.0, 0.015, -0.005]
    est = detectable_effect(diffs)
    sd = stdev(diffs)
    assert est.source == "paired"
    assert est.n_gw == 6
    assert est.sd_diff == pytest.approx(sd)
    assert est.se == pytest.approx(sd / math.sqrt(6))
    assert est.detectable_effect == pytest.approx(_Z * sd / math.sqrt(6))
    # The planned window can pair more GWs than the earlier run had.
    longer = detectable_effect(diffs, n_gw=24)
    assert longer.n_gw == 24
    assert longer.detectable_effect == pytest.approx(est.detectable_effect / 2)


def test_control_only_bound_uses_sqrt_two() -> None:
    losses = [2.1, 2.4, 1.9, 2.6, 2.2]
    est = detectable_effect_control_only(losses, n_gw=38)
    assert est.source == "control_only"
    assert est.sd_diff == pytest.approx(math.sqrt(2) * stdev(losses))
    assert est.detectable_effect == pytest.approx(
        _Z * math.sqrt(2) * stdev(losses) / math.sqrt(38)
    )
    assert detectable_effect_control_only(losses).n_gw == 5


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"diffs": [0.1]}, "need >= 2 paired GWs"),
        ({"diffs": [0.1, 0.2], "n_gw": 1}, "n_gw must be >= 2"),
        ({"diffs": [0.1, 0.2], "alpha": 0.0}, "alpha must be in"),
        ({"diffs": [0.1, 0.2], "alpha": 1.0}, "alpha must be in"),
        ({"diffs": [0.1, 0.2], "power": 1.0}, "power must be in"),
        ({"diffs": [0.1, 0.2], "power": 0.0}, "power must be in"),
    ],
)
def test_detectable_effect_rejects_bad_input(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        detectable_effect(**kwargs)


def test_control_only_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="need >= 2 control GWs"):
        detectable_effect_control_only([1.0])
    with pytest.raises(ValueError, match="n_gw must be >= 2"):
        detectable_effect_control_only([1.0, 2.0], n_gw=1)


def test_describe_to_dict_and_format() -> None:
    paired = detectable_effect([0.01, -0.01, 0.02], n_gw=38)
    text = paired.describe()
    assert text.startswith("power: this window detects ΔRMSE >= ")
    assert "at 80% power (alpha 0.05" in text
    assert "paired per-GW series of a previous run, n=38" in text
    bound = detectable_effect_control_only([2.0, 2.5, 1.5], metric="brier_60")
    assert "Δbrier_60" in bound.describe()
    assert "upper bound from the control's per-GW variance" in bound.describe()
    payload = paired.to_dict()
    assert payload["detectable_effect"] == paired.detectable_effect
    assert payload["source"] == "paired"
    assert payload["message"] == text
    json.dumps(payload)
    assert format_power(paired) == f"\n  {text}"
    assert "no earlier backtest run" in format_power(None)


def test_min_effect_warning() -> None:
    est = detectable_effect([0.01, -0.01, 0.02, 0.0])
    assert min_effect_warning(est, est.detectable_effect) is None
    assert min_effect_warning(est, est.detectable_effect * 2) is None
    warning = min_effect_warning(est, est.detectable_effect / 10)
    assert warning is not None
    assert "most likely end inconclusive" in warning


def test_guardrail_margin_warning() -> None:
    est = detectable_effect([0.01, -0.01, 0.02, 0.0], metric="log_60")
    assert guardrail_margin_warning(est, est.detectable_effect) is None
    assert guardrail_margin_warning(est, est.detectable_effect * 2) is None
    warning = guardrail_margin_warning(est, est.detectable_effect / 10)
    assert warning is not None
    assert warning.startswith(
        f"guardrail log_60 max_worsening {est.detectable_effect / 10:g} is below"
    )
    assert "most likely stay unresolved" in warning


_finite = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)


@given(
    diffs=st.lists(_finite, min_size=2, max_size=40).filter(
        lambda xs: stdev(xs) > 1e-6
    ),
    shift=st.floats(min_value=-5.0, max_value=5.0),
    scale=st.floats(min_value=0.1, max_value=10.0),
)
def test_detectable_effect_properties(
    diffs: list[float], shift: float, scale: float
) -> None:
    """Shift-invariant, scale-equivariant, and 1/sqrt(n) in the planned GWs."""
    base = detectable_effect(diffs).detectable_effect
    assert base > 0
    shifted = detectable_effect([d + shift for d in diffs]).detectable_effect
    assert shifted == pytest.approx(base, rel=1e-6, abs=1e-9)
    scaled = detectable_effect([d * scale for d in diffs]).detectable_effect
    assert scaled == pytest.approx(base * scale, rel=1e-6)
    four_x = detectable_effect(diffs, n_gw=4 * len(diffs)).detectable_effect
    assert four_x == pytest.approx(base / 2, rel=1e-9)
    # More power or a stricter alpha needs a larger effect.
    assert detectable_effect(diffs, power=0.9).detectable_effect > base
    assert detectable_effect(diffs, alpha=0.01).detectable_effect > base
    bound = detectable_effect_control_only(diffs).detectable_effect
    assert bound == pytest.approx(base * math.sqrt(2), rel=1e-9)


# --- reading earlier runs ---------------------------------------------------


def _ledger(model_id: str, rows: list[tuple[str, int, float, float]]) -> pl.DataFrame:
    """Two players per (season, gw) so per-GW RMSE is defined."""
    out: list[dict[str, Any]] = []
    for season, gw, xpts, actual in rows:
        for player in (1, 2):
            out.append(
                {
                    "model_id": model_id,
                    "horizon": 1,
                    "target_season": season,
                    "target_gw": gw,
                    "player_key": player,
                    "xpts": xpts + player,
                    "actual_pts": actual + player,
                }
            )
    return pl.DataFrame(out)


class _FakeStore:
    catalog: pl.DataFrame = pl.DataFrame()
    ledgers: dict[str, pl.DataFrame] = {}  # noqa: RUF012 — test double

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def runs(self, *, spec_name: str, run_type: str) -> pl.DataFrame:
        if self.catalog.is_empty():
            return self.catalog
        return self.catalog.filter(
            (pl.col("spec_label") == spec_name) & (pl.col("run_type") == run_type)
        )

    def ledger(self, runs: list[str]) -> pl.DataFrame:
        return pl.concat([self.ledgers[r] for r in runs])


def _catalog(rows: list[tuple[str, str, str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema=["run_id", "spec_label", "model_id", "mode", "as_of_season"],
        orient="row",
    ).with_columns(pl.lit("predict").alias("run_type"))


@pytest.fixture
def fake_store(monkeypatch: pytest.MonkeyPatch) -> type[_FakeStore]:
    _FakeStore.catalog = _catalog(
        [
            ("r1_old", "ctrl", "m_c", "backtest", "2024-25"),
            ("r2_new", "ctrl", "m_c", "backtest", "2024-25"),
            ("r3_live", "ctrl", "m_c", "live", "2024-25"),
            ("r4_other_season", "ctrl", "m_c", "backtest", "2023-24"),
            ("r5_trt", "trt", "m_t", "backtest", "2024-25"),
            ("r6_late_gws", "ctrl", "m_c", "backtest", "2024-25"),
        ]
    )
    _FakeStore.ledgers = {
        "r1_old": _ledger("m_c", [("2024-25", g, 3.0, 2.0) for g in (1, 2, 3)]),
        "r2_new": _ledger("m_c", [("2024-25", g, 3.0, 1.0) for g in (2, 3, 4)]),
        "r3_live": _ledger("m_c", [("2024-25", 5, 9.0, 0.0)]),
        "r4_other_season": _ledger("m_c", [("2023-24", 1, 9.0, 0.0)]),
        "r6_late_gws": _ledger("m_c", [("2024-25", 30, 9.0, 0.0)]),
        "r5_trt": _ledger(
            "m_t", [("2024-25", g, 2.0 + g / 10, 1.0) for g in (1, 2, 3, 4)]
        ),
    }
    monkeypatch.setattr(fplt.store, "Store", _FakeStore)
    return _FakeStore


def test_prior_window_losses_latest_run_wins_inside_the_window(
    fake_store: type[_FakeStore], tmp_path: Path
) -> None:
    del fake_store
    losses = prior_window_losses(
        tmp_path, "ctrl", seasons=["2024-25"], from_gw=1, to_gw=3
    )
    assert losses["target_gw"].to_list() == [1, 2, 3]
    # GW1 only in the old run (error 1); GW2-3 from the newer run (error 2).
    assert losses["loss"].to_list() == pytest.approx([1.0, 2.0, 2.0])
    assert prior_window_losses(
        tmp_path, "nobody", seasons=["2024-25"], from_gw=1, to_gw=3
    ).is_empty()
    assert prior_window_losses(
        tmp_path, "ctrl", seasons=["2022-23"], from_gw=1, to_gw=3
    ).is_empty()


def test_window_power_estimate_paired_control_only_and_none(
    fake_store: type[_FakeStore], tmp_path: Path
) -> None:
    window: dict[str, Any] = {"seasons": ["2024-25"], "from_gw": 1, "to_gw": 4}
    paired = window_power_estimate(tmp_path, control="ctrl", treatment="trt", **window)
    assert paired is not None
    assert paired.source == "paired"
    assert paired.n_gw == 4
    ctrl = [1.0, 2.0, 2.0, 2.0]
    trt = [1.0 + g / 10 for g in (1, 2, 3, 4)]
    diffs = [c - t for c, t in zip(ctrl, trt, strict=True)]
    assert paired.sd_diff == pytest.approx(stdev(diffs))
    only = window_power_estimate(tmp_path, control="ctrl", treatment="none", **window)
    assert only is not None
    assert only.source == "control_only"
    assert only.sd_diff == pytest.approx(math.sqrt(2) * stdev(ctrl))
    assert (
        window_power_estimate(tmp_path, control="none", treatment="trt", **window)
        is None
    )
    one_gw = {"seasons": ["2024-25"], "from_gw": 2, "to_gw": 2}
    assert (
        window_power_estimate(tmp_path, control="ctrl", treatment="trt", **one_gw)
        is None
    )
    fake_store.catalog = pl.DataFrame()
    assert (
        window_power_estimate(tmp_path, control="ctrl", treatment="trt", **window)
        is None
    )


def test_window_power_estimate_on_an_empty_data_root(tmp_path: Path) -> None:
    estimate = window_power_estimate(
        tmp_path,
        control="dc_layered_v4",
        treatment="dc_layered_v2",
        seasons=["2024-25"],
        from_gw=1,
        to_gw=38,
    )
    assert estimate is None


# --- promote-eval wiring ----------------------------------------------------

_FAKE = detectable_effect([0.01, -0.02, 0.03, 0.0], n_gw=38)


def test_loop_config_power_defaults() -> None:
    loop = load_loop_config()
    assert loop.power_alpha == 0.05
    assert loop.power_target == 0.8


def test_dry_run_prints_the_power_line(tmp_path: Path) -> None:
    spec = load_eval_spec("example_model_lgbm_vs_rolling")
    with patch(
        "fplt.backtest.promote_eval.window_power_estimate", return_value=_FAKE
    ) as called:
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=True, output_dir=tmp_path / "out"
        )
    assert _FAKE.describe() in result.recommendation
    assert result.preflight.power == _FAKE
    kwargs = called.call_args.kwargs
    assert kwargs["alpha"] == 0.05
    assert kwargs["power"] == 0.8
    assert kwargs["control"] == spec.control
    none = execute_promote_eval(
        spec, data_dir=tmp_path, dry_run=True, output_dir=tmp_path / "out2"
    )
    assert "no earlier backtest run of the control" in none.recommendation
    assert none.preflight.power is None


def test_window_power_skips_equivalence_and_survives_read_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    spec = load_eval_spec("example_model_lgbm_vs_rolling")
    plan = plan_promote_eval(spec, dry_run=True)
    equivalence = spec.model_copy(update={"kind": "refactor"})
    with patch("fplt.backtest.promote_eval.window_power_estimate") as called:
        assert _window_power(equivalence, plan, tmp_path) is None
    called.assert_not_called()
    with patch(
        "fplt.backtest.promote_eval.window_power_estimate",
        side_effect=OSError("catalog unreadable"),
    ):
        assert _window_power(spec, plan, tmp_path) is None
    assert "power estimate unavailable: catalog unreadable" in caplog.text


@pytest.mark.skip(reason="promote-eval A/B runner retired (#463)")
def test_execute_records_power_in_audit(tmp_path: Path) -> None:
    from tests.unit.test_promote_eval import _seed_pens_store

    _seed_pens_store(tmp_path, order=None, source="vaastav")
    loaded = load_eval_spec("pens_order_involvement_ab")
    spec = loaded.model_copy(
        update={
            "gates": loaded.gates.model_copy(update={"inert": InertSpec(enabled=False)})
        }
    )
    out = tmp_path / "out"
    with (
        patch("fplt.backtest.promote_eval.git_is_dirty", return_value=False),
        patch("fplt.backtest.promote_eval.window_power_estimate", return_value=_FAKE),
    ):
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=False, to_gw=1, output_dir=out
        )
    assert result.preflight.power == _FAKE
    audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    assert audit["power"]["detectable_effect"] == pytest.approx(_FAKE.detectable_effect)
    assert isinstance(result.preflight.power, PowerEstimate)


@pytest.mark.skip(reason="promote-eval A/B runner retired (#463)")
def test_prediction_path_summary_json_records_power(tmp_path: Path) -> None:
    from tests.unit.test_inert_wiring import _FakeCompare
    from tests.unit.test_promote_eval import _seed_pens_store

    _seed_pens_store(tmp_path, order=1)
    spec = load_eval_spec("pens_order_involvement_ab")
    out = tmp_path / "out"
    with (
        patch("fplt.backtest.promote_eval.git_is_dirty", return_value=False),
        patch(
            "fplt.backtest.promote_eval._run_components",
            return_value=(None, None, None),
        ),
        patch("fplt.backtest.promote_eval.compare_models", return_value=_FakeCompare()),
        patch("fplt.backtest.promote_eval._inert_full_window", return_value=None),
        patch("fplt.backtest.promote_eval._prediction_deltas", return_value={}),
        patch("fplt.backtest.promote_eval._folds_from_compare", return_value=[]),
        patch("fplt.backtest.promote_eval.window_power_estimate", return_value=_FAKE),
    ):
        execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=False, to_gw=1, output_dir=out
        )
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["power"]["message"] == _FAKE.describe()

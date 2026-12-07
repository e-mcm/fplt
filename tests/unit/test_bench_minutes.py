"""Explicit bench-appearance minutes model (A2c)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import fplt.models.components.minutes  # noqa: F401 — registers components
from fplt.data.pit import PITData
from fplt.models.components.minutes.bench import BenchMinutes
from fplt.models.components.minutes.empirical_v2 import EmpiricalMinutesV2
from fplt.models.spec import ModelSpec, get_component, load_model_specs
from fplt.models.spec_identity import without_data_sources as _undeclared
from fplt.types import GWKey
from tests.unit.test_minutes_v2 import _SEASON, _spec, _store

# (player, position, team, gw, minutes, starts): 5 starts, 3 cameos, 2 unused.
_ROTATION = [
    (1, "MID", 1, gw, minutes, starts)
    for gw, minutes, starts in zip(
        range(1, 11),
        [90, 20, 90, 0, 90, 20, 90, 0, 90, 20],
        [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        strict=True,
    )
]


def _bench_spec(**params: object) -> ModelSpec:
    base = _spec(soft_squad=False, logistic_blend=0.0, **params)
    return ModelSpec(name="bench_test", kind="bench_minutes", params=base.params)


def _p_played(model: EmpiricalMinutesV2, store_path: Path, stats: list) -> float:
    store = _store(store_path, stats=stats, status={1: ("a", 100.0)}, max_gw=11)
    view = PITData(store).view(GWKey(_SEASON, 11))
    model.fit(view)
    dist = model.predict(view, pl.DataFrame({"player_key": [1], "fixture_id": [11]}))
    return float(1.0 - dist.pmf[0, 0])


def test_v2_double_discounts_cameos_and_bench_fixes_it(tmp_path: Path) -> None:
    """Regression for the A2c finding: v2 P(sub) = rate_sub · (1 − P(start)).

    The player played 8 of 10 available games (5 starts, 3 cameos). With the
    empirical start rate (logistic_blend 0) v2 gives 0.5 + 0.3 · 0.5 = 0.65;
    the bench model gives 0.5 + 0.6 · 0.5 = 0.8, the realised rate.
    """
    v2 = EmpiricalMinutesV2(_spec(soft_squad=False, logistic_blend=0.0))
    bench = BenchMinutes(_bench_spec())
    assert _p_played(v2, tmp_path / "v2", _ROTATION) == pytest.approx(0.65)
    assert _p_played(bench, tmp_path / "bench", _ROTATION) == pytest.approx(0.8)


def test_bench_rate_shrinks_toward_the_position(tmp_path: Path) -> None:
    # Player 2 (same position) never came off the bench in 4 non-starts.
    stats = _ROTATION + [
        (2, "MID", 1, gw, 0 if gw % 2 else 90, 0 if gw % 2 else 1)
        for gw in range(3, 11)
    ]
    store = _store(
        tmp_path, stats=stats, status={1: ("a", 100.0), 2: ("a", 100.0)}, max_gw=11
    )
    model = BenchMinutes(_bench_spec(bench_shrinkage=2.0))
    model.fit(PITData(store).view(GWKey(_SEASON, 11)))
    # Position rate: 3 cameos in 9 MID non-starts.
    assert model._bench_position["MID"] == pytest.approx(3 / 9)
    assert model._bench_rate[1] == pytest.approx((3 + 2 * 3 / 9) / (5 + 2))
    assert model._bench_rate[2] == pytest.approx((0 + 2 * 3 / 9) / (4 + 2))
    # Unknown players fall back to the position, then the global, rate.
    assert model._sub_probability(
        9, "MID", base_sub=0.0, blended=0.0, start=0.25, gate=0.8
    ) == pytest.approx(0.8 * 0.75 * 3 / 9)
    assert model._sub_probability(
        9, "GK", base_sub=0.0, blended=0.0, start=0.0, gate=1.0
    ) == pytest.approx(model._bench_global)


def test_bench_window_keeps_recent_non_starts(tmp_path: Path) -> None:
    store = _store(tmp_path, stats=_ROTATION, status={1: ("a", 100.0)}, max_gw=11)
    model = BenchMinutes(_bench_spec(bench_window=2, bench_shrinkage=0.0))
    model.fit(PITData(store).view(GWKey(_SEASON, 11)))
    # Last two non-starts: GW8 (unused) and GW10 (cameo).
    assert model._bench_rate[1] == pytest.approx(0.5)


def test_team_budget_counts_cameos_per_match(tmp_path: Path) -> None:
    store = _store(tmp_path, stats=_ROTATION, status={1: ("a", 100.0)}, max_gw=11)
    model = BenchMinutes(_bench_spec(team_sub_window=2))
    model.fit(PITData(store).view(GWKey(_SEASON, 11)))
    # Team 1 matches: 3 of 10 had a cameo; the last two (GW9, GW10) 0 and 1.
    assert model._league_subs == pytest.approx(0.3)
    assert model._team_subs == {1: pytest.approx(0.5)}


def _context(n: int, team: int = 1) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": list(range(n)),
            "fixture_id": [11] * n,
            "team_key": [team] * n,
        }
    )


def test_project_subs_moves_team_total_toward_the_budget() -> None:
    model = BenchMinutes(_bench_spec(sub_budget_strength=1.0))
    model._team_subs = {1: 2.0}
    p_start = np.zeros(12)
    p_start[0] = 0.95
    p_sub = np.full(12, 0.1)
    out = model._project_subs(_context(12), p_start, p_sub)
    # Scale 2.0 / 1.2; row 0 is capped by 1 − P(start) = 0.05.
    assert out[1] == pytest.approx(0.1 * 2.0 / 1.2)
    assert out[0] == pytest.approx(0.05)
    assert np.all(out + p_start <= 1.0 + 1e-12)
    # Unknown team → league budget.
    model._league_subs = 1.2
    same = model._project_subs(_context(12, team=7), np.zeros(12), p_sub)
    assert np.allclose(same, p_sub)


def test_project_subs_skips_partial_calls_and_zero_strength() -> None:
    model = BenchMinutes(_bench_spec(sub_budget_strength=1.0))
    model._team_subs = {1: 4.0}
    p_sub = np.full(3, 0.1)
    assert np.array_equal(model._project_subs(_context(3), np.zeros(3), p_sub), p_sub)
    zero = np.zeros(12)
    assert np.array_equal(model._project_subs(_context(12), zero, zero), zero)
    off = BenchMinutes(_bench_spec(sub_budget_strength=0.0))
    p_sub12 = np.full(12, 0.1)
    assert off._project_subs(_context(12), zero, p_sub12) is p_sub12


def test_v2_hooks_are_identity() -> None:
    """The v2 refactor hooks reproduce the released formula exactly."""
    v2 = EmpiricalMinutesV2(_spec())
    assert v2._sub_probability(
        1, "MID", base_sub=0.3, blended=0.5, start=0.4, gate=0.8
    ) == pytest.approx(0.3 * 0.8 * 0.5)
    p_sub = np.full(12, 0.1)
    assert v2._project_subs(_context(12), np.zeros(12), p_sub) is p_sub


def test_empty_history_keeps_fallbacks(tmp_path: Path) -> None:
    store = _store(tmp_path, stats=_ROTATION, status={1: ("a", 100.0)}, max_gw=11)
    model = BenchMinutes(_bench_spec())
    model.fit(PITData(store).view(GWKey(_SEASON, 1)))
    assert model._bench_rate == {}
    assert model._team_subs == {}
    dist = model.predict(
        PITData(store).view(GWKey(_SEASON, 1)),
        pl.DataFrame({"player_key": [1], "fixture_id": [1]}),
    )
    assert dist.pmf.sum() == pytest.approx(1.0)


def test_bad_bench_params_are_refused() -> None:
    with pytest.raises(ValueError, match="bench_window"):
        BenchMinutes(_bench_spec(bench_window=0))
    with pytest.raises(ValueError, match="sub_budget_strength"):
        BenchMinutes(_bench_spec(sub_budget_strength=1.5))


def test_bench_specs_load_with_hard_starters_ablation() -> None:
    specs = load_model_specs()
    assert get_component("bench_minutes") is BenchMinutes
    production = specs["dc_layered_v4"]
    treatment = specs["dc_layered_bench_minutes_v1"]
    no_hard = specs["dc_layered_bench_minutes_nohard_v1"]
    control_no_hard = specs["dc_layered_nohard_v1"]
    # Until the composites declare data_sources (F1 step 28), compare
    # the standalone spec without its declarations.
    assert treatment.components["minutes"] == _undeclared(specs["bench_minutes_v1"])
    v2_params = production.components["minutes"].params
    bench_params = treatment.components["minutes"].params
    assert {k: bench_params[k] for k in v2_params} == v2_params
    assert treatment.params == production.params
    assert no_hard.params["hard_starters"] is False
    assert no_hard.components == treatment.components
    assert control_no_hard.params["hard_starters"] is False
    assert control_no_hard.components == production.components
    for slot in ("score", "involvement", "other"):
        assert treatment.components[slot] == production.components[slot]

# pyright: reportPrivateUsage=false
"""Per-line gaps from the candidate / shadow line tables in the brief (#496)."""

from __future__ import annotations

import polars as pl

from fplt.loop.brief import build_brief, format_brief_md
from fplt.loop.config import LoopConfig
from tests.unit.test_loop_brief import (
    _SEASON,
    _forecast_agg_rows,
    _line_cmp_rows,
    _misses_rows,
)


def _cfg() -> LoopConfig:
    return LoopConfig(top_n=50)


def _fc_row(
    model_id: str,
    metric: str,
    value: float,
    lo: float | None,
    hi: float | None,
    *,
    gw: int | None = None,
    season: str = _SEASON,
) -> dict[str, object]:
    return {
        "model_id": model_id,
        "season": season,
        "gw": gw,
        "slice": "all",
        "metric": metric,
        "value": value,
        "ci_lo": lo,
        "ci_hi": hi,
        "n": 120,
        "schema_version": 1,
    }


def _pt_rows(line: str, model_id: str, biases: list[float]) -> list[dict[str, object]]:
    return [
        {
            "line": line,
            "model_id": model_id,
            "season": _SEASON,
            "gw": i + 1,
            "metric": "mean_bias",
            "value": b,
            "n": 100,
            "schema_version": 1,
        }
        for i, b in enumerate(biases)
    ]


def _line_fc() -> pl.DataFrame:
    return pl.DataFrame(
        [
            _fc_row("challenger", "pit_coverage_90", 0.6, 0.55, 0.65),
            _fc_row("challenger", "pit_coverage_50", 0.5, 0.45, 0.55),  # CI covers
            _fc_row("challenger", "pit_coverage_90", 0.1, 0.0, 0.2, gw=4),  # per GW
            _fc_row("old", "pit_coverage_90", 0.1, 0.0, 0.2, season="2000-01"),
            _fc_row("challenger", "mz_slope", 0.4, None, None),  # null CI
        ],
        schema_overrides={"ci_lo": pl.Float64, "ci_hi": pl.Float64},
    )


def _line_pt() -> pl.DataFrame:
    rows = (
        _pt_rows("shadow_a", "ep_next", [0.5, 0.6, 0.55, 0.45])  # biased
        + _pt_rows("shadow_b", "other", [0.3, -0.3, 0.2, -0.2])  # CI covers 0
        + _pt_rows("shadow_c", "single", [0.9])  # one GW: no CI
        + _pt_rows("shadow_d", "future", [0.0, 0.0, 0.0, 0.0, 5.0, 5.0])
    )
    return pl.DataFrame(rows)


def _kwargs() -> dict[str, object]:
    return {
        "season": _SEASON,
        "gw": 4,
        "config": _cfg(),
        "forecast_score_agg": _forecast_agg_rows(),
        "biggest_misses": _misses_rows(),
        "line_comparison": _line_cmp_rows(),
    }


def test_line_gaps_ranked_labelled_with_evidence_and_ci() -> None:
    brief = build_brief(
        **_kwargs(),  # type: ignore[arg-type]
        line_forecast_score_agg=_line_fc(),
        line_point_score_agg=_line_pt(),
    )
    ids = {g.gap_id: g for g in brief.gaps}
    cal = ids["other.line_gap.challenger.pit_coverage_90.all"]
    bias = ids["other.line_gap.ep_next.shadow_a.mean_bias"]
    assert cal.kind == bias.kind == "line_gap"
    assert cal.evidence.table == "line_forecast_score_agg"
    assert cal.evidence.row_keys["model_id"] == "challenger"
    assert abs(cal.effect_size - 0.3) < 1e-9
    assert bias.evidence.table == "line_point_score_agg"
    assert bias.evidence.row_keys["line"] == "shadow_a"
    assert bias.evidence.n == 400
    assert bias.evidence.ci_lo > 0.0
    # Excluded: CI covers target, per-GW rows, other season, null CI, one GW,
    # GWs beyond the analysis GW, bias CI covering zero.
    line_ids = {k for k in ids if k.startswith("other.line_gap.")}
    assert line_ids == {
        "other.line_gap.challenger.pit_coverage_90.all",
        "other.line_gap.ep_next.shadow_a.mean_bias",
    }
    for gap in brief.gaps:
        assert gap.evidence.ci_lo <= gap.evidence.ci_hi
        assert gap.season_to_date
    evs = [g.approx_ev for g in brief.gaps]
    assert evs == sorted(evs, reverse=True)
    assert [g.rank for g in brief.gaps] == list(range(1, len(brief.gaps) + 1))
    assert "other.line_gap.challenger" in format_brief_md(brief)


def test_primary_only_brief_is_byte_identical() -> None:
    base = build_brief(**_kwargs())  # type: ignore[arg-type]
    empty_fc = _line_fc().clear()
    empty_pt = _line_pt().clear()
    for fc, pt in [(None, None), (empty_fc, empty_pt), (empty_fc, None)]:
        other = build_brief(
            **_kwargs(),  # type: ignore[arg-type]
            line_forecast_score_agg=fc,
            line_point_score_agg=pt,
        )
        assert other.model_dump_json() == base.model_dump_json()
        assert format_brief_md(other) == format_brief_md(base)


def test_line_gaps_deterministic() -> None:
    kw = {
        **_kwargs(),
        "line_forecast_score_agg": _line_fc(),
        "line_point_score_agg": _line_pt(),
    }
    a = build_brief(**kw)  # type: ignore[arg-type]
    b = build_brief(**kw)  # type: ignore[arg-type]
    assert a.model_dump_json() == b.model_dump_json()

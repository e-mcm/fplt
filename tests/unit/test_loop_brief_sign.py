"""A result that favours production is never a gap (bug:meaning).

GW14 and GW16 2026-27 briefs ranked the ``ep_next_h3`` baseline as the top
"planner gap" because it was 86 / 96 points *behind* the primary: the brief
ranked ``abs(cumulative_diff)`` and lost the sign.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from fplt.loop.brief import build_brief, write_brief
from fplt.loop.config import LoopConfig
from fplt.schemas.loop_brief import BRIEF_SCHEMA_VERSION, BriefGap, LoopBrief
from tests.unit.test_loop_brief import _SEASON, _attribution_rows, _line_cmp_rows


def _cfg() -> LoopConfig:
    return LoopConfig(top_n=50)


def _line(line: str, diff: int, lo: float, hi: float) -> pl.DataFrame:
    """One season-to-date comparison row: ``diff`` = line minus primary."""
    return (
        _line_cmp_rows()
        .head(1)
        .with_columns(
            pl.lit(line).alias("line"),
            pl.lit(diff).cast(pl.Int64).alias("cumulative_diff"),
            pl.lit(lo).alias("ci_lo"),
            pl.lit(hi).alias("ci_hi"),
        )
    )


def _gap_ids(**tables: pl.DataFrame) -> list[str]:
    brief = build_brief(season=_SEASON, gw=10, config=_cfg(), **tables)
    return [g.gap_id for g in brief.gaps]


def test_line_behind_primary_is_not_a_gap() -> None:
    """The GW16 row: ``ep_next`` 96 points behind us, CI [-153, -30]."""
    behind = _line("ep_next_h3", -96, -153.0, -30.0)
    assert _gap_ids(line_comparison=behind) == []


def test_line_ahead_of_primary_is_a_gap() -> None:
    ahead = _line("ep_next_h3", 96, 30.0, 153.0)
    assert _gap_ids(line_comparison=ahead) == ["planner.line_gap.ep_next_h3.chips"]


def test_only_the_line_ahead_is_listed() -> None:
    both = pl.concat(
        [_line("v4_h7", -90, -120.0, -60.0), _line("v4_h5", 12, 4.0, 20.0)]
    )
    assert _gap_ids(line_comparison=both) == ["planner.line_gap.v4_h5.chips"]


def test_oracle_component_that_scores_worse_is_not_a_gap() -> None:
    """Negative gain: production's component beat the oracle swap on the metric."""
    worse = _attribution_rows().with_columns(
        pl.when(pl.col("component") == "scoreline")
        .then(-2.0)
        .otherwise(pl.col("gain"))
        .alias("gain"),
        pl.when(pl.col("component") == "scoreline")
        .then(-3.0)
        .otherwise(pl.col("ci_lo"))
        .alias("ci_lo"),
        pl.when(pl.col("component") == "scoreline")
        .then(-1.0)
        .otherwise(pl.col("ci_hi"))
        .alias("ci_hi"),
    )
    ids = _gap_ids(error_attribution=worse)
    assert "scoreline.component_share.MID.mid" not in ids
    assert "minutes.component_share.MID.mid" in ids


def _gap(kind: str, statistic: float, component: str = "planner") -> BriefGap:
    return BriefGap.model_validate(
        {
            "gap_id": f"{component}.{kind}.x",
            "kind": kind,
            "component": component,
            "evidence": {
                "statistic": statistic,
                "ci_lo": statistic - 1.0,
                "ci_hi": statistic + 1.0,
                "n": 3,
                "table": "line_comparison",
            },
            "approx_ev": abs(statistic),
            "oracle_share": 1.0,
            "effect_size": abs(statistic),
            "ci_width": 2.0,
            "rank": 1,
        }
    )


@pytest.mark.parametrize("kind", ["line_gap", "component_share"])
@pytest.mark.parametrize("statistic", [-96.0, 0.0])
def test_schema_rejects_a_strength_ranked_as_a_gap(kind: str, statistic: float) -> None:
    """Kind guard: a one-sided gap must carry a positive statistic."""
    with pytest.raises(ValidationError, match="favours production"):
        LoopBrief(season=_SEASON, gw=10, gaps=[_gap(kind, statistic)])


@pytest.mark.parametrize(
    ("kind", "component"), [("selection_bias", "planner"), ("line_gap", "other")]
)
def test_schema_allows_negative_two_sided_gaps(kind: str, component: str) -> None:
    """Bias and calibration are failures in either direction."""
    gap = _gap(kind, -0.8, component)
    assert LoopBrief(season=_SEASON, gw=10, gaps=[gap]).gaps == [gap]


def test_version_1_brief_with_the_bug_still_loads(tmp_path: Path) -> None:
    """Stored write-once briefs predate the guard and must stay readable."""
    old = LoopBrief(
        schema_version=1, season=_SEASON, gw=10, gaps=[_gap("line_gap", -96.0)]
    )
    path, _ = write_brief(tmp_path, old)
    loaded = LoopBrief.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert loaded == old
    assert BRIEF_SCHEMA_VERSION > 1

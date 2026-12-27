"""Planner losses: hindsight points left behind, kept apart from ranked gaps."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from fplt.analysis.proposals_ui import proposals_panel_frame
from fplt.automation import post_gw as pg
from fplt.loop.brief import (
    WEEKLY_DECISIONS_FILE,
    build_brief,
    format_brief_md,
    run_loop_brief,
)
from fplt.loop.config import LoopConfig
from fplt.schemas.loop_brief import LoopBrief
from fplt.schemas.manifests import AsOfDeadline
from fplt.schemas.weekly_report import WeeklyDecisionScoreSchema
from fplt.store.runs import RunWriter, run_dir
from tests.post_gw_slate import scored_slate
from tests.unit.test_loop_brief import _SEASON, _attribution_rows
from tests.unit.test_post_gw_attribution import _run

_CAPTAINCY = "planner.decision_regret.captaincy"
_LINEUP = "planner.decision_regret.lineup"


def _weekly(
    captaincy: list[int], lineup: list[int], *, season: str = _SEASON, first_gw: int = 7
) -> pl.DataFrame:
    """``WeeklyDecisionScoreSchema`` rows with the given points lost per GW."""
    rows = [
        {
            "model_id": "m",
            "season": season,
            "gw": first_gw + i,
            "gw_kind": "normal",
            "plan_ev": 60.0,
            "realised_points": 50,
            "realised_minus_plan_ev": -10.0,
            "hindsight_best": 50 + cap + line,
            "regret": cap + line,
            "captaincy_regret": cap,
            "hit": 0.0,
            "hit_payback_to_date": 0.0,
            "season_points_to_date": 50 * (i + 1),
            "points_at_rank": None,
            "percentile": None,
        }
        for i, (cap, line) in enumerate(zip(captaincy, lineup, strict=True))
    ]
    frame = pl.DataFrame(
        rows, schema_overrides={"points_at_rank": pl.Float64, "percentile": pl.Float64}
    )
    WeeklyDecisionScoreSchema.validate(frame)
    return frame


def _brief(weekly: pl.DataFrame | None, **kw: Any) -> LoopBrief:
    kw.setdefault("config", LoopConfig(top_n=8))
    return build_brief(season=_SEASON, gw=10, weekly_decisions=weekly, **kw)


def test_mean_loss_per_gw_split_into_captaincy_and_lineup() -> None:
    brief = _brief(_weekly([7, 2, 0, 6], [0, 8, 12, 20]))
    by_id = {loss.gap_id: loss for loss in brief.planner_losses}
    assert [loss.gap_id for loss in brief.planner_losses] == [_LINEUP, _CAPTAINCY]
    assert [loss.rank for loss in brief.planner_losses] == [1, 2]
    lineup = by_id[_LINEUP].evidence
    half = 1.96 * float(np.std([0, 8, 12, 20], ddof=1)) / 2.0
    assert lineup.statistic == pytest.approx(10.0)
    assert (lineup.ci_lo, lineup.ci_hi) == pytest.approx((10.0 - half, 10.0 + half))
    assert lineup.n == 4
    assert lineup.row_keys["gws"] == [7, 8, 9, 10]
    assert by_id[_CAPTAINCY].evidence.statistic == pytest.approx(3.75)


def test_interval_never_goes_below_zero() -> None:
    (loss,) = _brief(_weekly([0, 0, 9], [0, 0, 0])).planner_losses
    assert loss.gap_id == _CAPTAINCY
    assert loss.evidence.ci_lo == 0.0


def test_losses_do_not_compete_with_ranked_gaps() -> None:
    """Hindsight points would otherwise top every brief on scale alone."""
    without = _brief(None, error_attribution=_attribution_rows())
    with_losses = _brief(
        _weekly([30, 30], [40, 40]), error_attribution=_attribution_rows()
    )
    assert with_losses.gaps == without.gaps
    assert without.planner_losses == []


@pytest.mark.parametrize(
    "weekly",
    [
        None,
        pl.DataFrame(),
        _weekly([6], [20]),  # one GW: no interval
        _weekly([0, 0], [0, 0]),  # nothing lost
        _weekly([6, 6], [9, 9], season="2000-01"),
        _weekly([6, 6], [9, 9], first_gw=11),  # after the analysed GW
    ],
    ids=["none", "empty", "one-gw", "no-loss", "other-season", "later-gws"],
)
def test_no_losses_without_evidence(weekly: pl.DataFrame | None) -> None:
    brief = _brief(weekly)
    assert brief.planner_losses == []
    assert "Planner losses" not in format_brief_md(brief)


def test_markdown_labels_losses_as_hindsight_even_without_gaps() -> None:
    md = format_brief_md(_brief(_weekly([4, 6], [10, 20])))
    assert "_No gaps with evidence and a CI._" in md
    assert "## Planner losses (hindsight)" in md
    assert "includes luck" in md
    assert f"| `{_CAPTAINCY}` | 5 |" in md
    assert f"| `{_LINEUP}` | 15 |" in md


def test_proposals_may_cite_a_planner_loss() -> None:
    brief = _brief(
        _weekly([4, 6], [10, 20]),
        error_attribution=_attribution_rows(),
        prior_attempts={_LINEUP: ["idea_a"]},
    )
    assert {_CAPTAINCY, _LINEUP} < {gap.gap_id for gap in brief.citable}
    assert brief.planner_losses[0].prior_attempts == ["idea_a"]
    panel = proposals_panel_frame([brief], [])
    row = panel.filter(pl.col("gap_id") == _LINEUP)
    assert row.select("kind", "component", "validation").row(0) == (
        "decision_regret",
        "planner",
        "no_spec",
    )


def test_loop_brief_cli_path_reads_the_stored_table(tmp_path: Path) -> None:
    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash="s" * 64,
        spec_label="rolling_mean_v1",
        model_id="rolling_mean_v1",
        as_of=[
            AsOfDeadline(
                season=_SEASON, gw=10, deadline_utc=datetime(2024, 9, 1, tzinfo=UTC)
            )
        ],
        horizon=1,
        purpose="post_gw",
        tags={"gw": f"{_SEASON}-10", "purpose": "post_gw"},
        auto_build_id=False,
    ) as writer:
        writer.write_parquet(WEEKLY_DECISIONS_FILE, _weekly([4, 6], [10, 20]))
        run_id = writer.run_id
    brief = run_loop_brief(tmp_path, season=_SEASON, gw=10)
    assert [loss.gap_id for loss in brief.planner_losses] == [_LINEUP, _CAPTAINCY]
    stored = json.loads((run_dir(tmp_path, run_id) / "brief.json").read_text("utf-8"))
    assert LoopBrief.model_validate(stored) == brief


def test_post_gw_run_writes_weekly_decisions_and_feeds_the_brief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def spy(**kwargs: Any) -> LoopBrief:
        seen.update(kwargs)
        return build_brief(**kwargs)

    monkeypatch.setattr(pg, "build_brief", spy)
    monkeypatch.setattr(pg, "resolve_error_attribution_driver", lambda: None)
    monkeypatch.setattr(pg, "resolve_signal_screen_driver", lambda: None)
    with scored_slate():
        path = _run(tmp_path, gws=[1, 2])
    weekly = pl.read_parquet(path / WEEKLY_DECISIONS_FILE)
    WeeklyDecisionScoreSchema.validate(weekly)
    assert weekly["gw"].to_list() == [1, 2]
    assert seen["weekly_decisions"].equals(weekly)
    attribution = pl.read_parquet(path / "attribution.parquet")
    latest = weekly.filter(pl.col("gw") == 2)
    assert latest["captaincy_regret"][0] == attribution["captaincy_regret"][0]
    assert (
        latest["regret"][0] - latest["captaincy_regret"][0]
        == attribution["xi_bench_regret"][0]
    )

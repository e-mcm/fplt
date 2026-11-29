"""Tests for proposals panel shaping (#451)."""

from __future__ import annotations

from pathlib import Path

from fplt.analysis.proposals_ui import proposals_panel_frame, scan_experiment_specs
from fplt.schemas.loop_brief import (
    BRIEF_SCHEMA_VERSION,
    BriefGap,
    GapEvidence,
    LoopBrief,
)


def _gap(gap_id: str = "minutes.signal.x", *, rank: int = 1) -> BriefGap:
    return BriefGap(
        gap_id=gap_id,
        kind="signal",
        component="minutes",
        evidence=GapEvidence(
            statistic=0.1,
            ci_lo=0.0,
            ci_hi=0.2,
            n=10,
            table="signal_screen",
            row_keys={},
        ),
        approx_ev=1.5,
        oracle_share=0.2,
        effect_size=0.1,
        ci_width=0.2,
        rank=rank,
    )


def test_proposals_panel_joins_brief_and_specs(tmp_path: Path) -> None:
    exp = tmp_path / "configs" / "experiments"
    exp.mkdir(parents=True)
    (exp / "blend.yaml").write_text(
        "gap_id: minutes.signal.x\nsummary: blend minutes\nest_gha_minutes: 45\n",
        encoding="utf-8",
    )
    (exp / "bad.yaml").write_text("not: [valid\n", encoding="utf-8")
    (exp / "orphan.yaml").write_text(
        "gap_id: unknown.gap\nhypothesis: orphan\n",
        encoding="utf-8",
    )
    specs = scan_experiment_specs(tmp_path)
    assert any(
        s["path"].endswith("blend.yaml") and s["validation"] == "ok" for s in specs
    )
    assert any("invalid" in str(s["validation"]) for s in specs)

    brief = LoopBrief(
        schema_version=BRIEF_SCHEMA_VERSION,
        season="2025-26",
        gw=12,
        gaps=[_gap(), _gap("minutes.signal.y", rank=2)],
    )
    panel = proposals_panel_frame([brief], specs)
    assert panel.height >= 3
    blend = panel.filter(panel["spec"].str.contains("blend.yaml"))
    assert blend.height == 1
    assert blend["validation"][0] == "ok"
    assert blend["est_gha_minutes"][0] == 45.0
    no_spec = panel.filter(panel["gap_id"] == "minutes.signal.y")
    assert no_spec["validation"][0] == "no_spec"


def test_empty_proposals_panel() -> None:
    assert proposals_panel_frame([], []).is_empty()


def test_scan_handles_missing_dir_and_bad_shapes(tmp_path: Path) -> None:
    assert scan_experiment_specs(tmp_path) == []
    exp = tmp_path / "configs" / "experiments"
    exp.mkdir(parents=True)
    (exp / "list.yml").write_text("- just\n- a\n- list\n", encoding="utf-8")
    (exp / "nogap.yaml").write_text("summary: no gap\n", encoding="utf-8")
    (exp / "badcost.yaml").write_text(
        "gap_id: g1\nest_gha_minutes: nope\n", encoding="utf-8"
    )
    rows = {r["path"]: r for r in scan_experiment_specs(tmp_path)}
    list_row = rows["configs/experiments/list.yml"]
    assert list_row["validation"] == "invalid:not_mapping"
    nogap = rows["configs/experiments/nogap.yaml"]
    assert nogap["validation"] == "invalid:missing_gap_id"
    badcost = rows["configs/experiments/badcost.yaml"]
    assert badcost["validation"] == "ok"
    assert badcost["est_gha_minutes"] is None

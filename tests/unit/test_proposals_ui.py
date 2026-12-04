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

_VALID_SPEC = """\
hypothesis: "Blend minutes improves Brier."
gap_ids:
  - minutes.signal.x
  - minutes.signal.y
base: production
intervention:
  patch:
    model.components.minutes.params.logistic_blend: 0.8
measures:
  - stage: component:minutes
    metrics: [brier_60]
expected_effect:
  direction: improve
  rough_size: 0.02
gates:
  type: superiority
  primary:
    stage: season
    metric: season_points
est_cost_minutes: 45
windows:
  primary: 2023-24
  confirm: 2024-25
"""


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
    exp = tmp_path / "configs" / "experiments" / "proposals"
    exp.mkdir(parents=True)
    (exp / "blend.yaml").write_text(_VALID_SPEC, encoding="utf-8")
    (exp / "bad.yaml").write_text("not: [valid\n", encoding="utf-8")
    (exp / "_template.yaml").write_text(_VALID_SPEC, encoding="utf-8")
    (tmp_path / "configs" / "experiments" / "register.yaml").write_text(
        "schema_version: 2\nentries: []\n", encoding="utf-8"
    )
    specs = scan_experiment_specs(tmp_path)
    paths = {s["path"] for s in specs}
    assert "configs/experiments/proposals/blend.yaml" in paths
    assert not any("_template" in p for p in paths)
    assert not any("register.yaml" in p for p in paths)
    blend_rows = [s for s in specs if s["path"].endswith("blend.yaml")]
    assert len(blend_rows) == 2  # gap_ids expanded
    assert all(s["validation"] == "ok" for s in blend_rows)
    assert blend_rows[0]["est_gha_minutes"] == 45.0
    # windows is required by ProposalSpec (#444): a spec without it is flagged.
    (exp / "nowin.yaml").write_text(
        _VALID_SPEC.replace("windows:\n  primary: 2023-24\n  confirm: 2024-25\n", ""),
        encoding="utf-8",
    )
    nowin = [
        s for s in scan_experiment_specs(tmp_path) if s["path"].endswith("nowin.yaml")
    ]
    assert nowin
    assert all(s["validation"].startswith("invalid:") for s in nowin)

    brief = LoopBrief(
        schema_version=BRIEF_SCHEMA_VERSION,
        season="2025-26",
        gw=12,
        gaps=[_gap(), _gap("minutes.signal.z", rank=2)],
    )
    panel = proposals_panel_frame([brief], specs)
    assert panel.height >= 3
    linked = panel.filter(
        (panel["gap_id"] == "minutes.signal.x")
        & panel["spec"].str.contains("blend.yaml")
    )
    assert linked.height == 1
    assert linked["validation"][0] == "ok"
    assert linked["est_gha_minutes"][0] == 45.0
    no_spec = panel.filter(panel["gap_id"] == "minutes.signal.z")
    assert no_spec["validation"][0] == "no_spec"


def test_empty_proposals_panel() -> None:
    assert proposals_panel_frame([], []).is_empty()


def test_scan_handles_missing_dir_and_soft_shapes(tmp_path: Path) -> None:
    assert scan_experiment_specs(tmp_path) == []
    exp = tmp_path / "configs" / "experiments" / "proposals"
    exp.mkdir(parents=True)
    (exp / "list.yml").write_text("- just\n- a\n- list\n", encoding="utf-8")
    (exp / "nogap.yaml").write_text(
        "hypothesis: no gap\nest_cost_minutes: 10\n", encoding="utf-8"
    )
    (exp / "soft.yaml").write_text(
        "hypothesis: soft ok\ngap_ids: [g1]\nest_cost_minutes: 12\n",
        encoding="utf-8",
    )
    rows = {r["path"]: r for r in scan_experiment_specs(tmp_path)}
    assert rows["configs/experiments/proposals/list.yml"]["validation"] == (
        "invalid:not_mapping"
    )
    assert "invalid" in rows["configs/experiments/proposals/nogap.yaml"]["validation"]
    soft = [
        r for r in scan_experiment_specs(tmp_path) if r["path"].endswith("soft.yaml")
    ]
    assert soft
    assert soft[0]["gap_id"] == "g1"
    assert soft[0]["est_gha_minutes"] == 12.0
    assert soft[0]["validation"].startswith("invalid:")

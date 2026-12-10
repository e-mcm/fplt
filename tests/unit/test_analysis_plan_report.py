"""Unit tests for ``fplt.analysis.plan_report`` (report.md section splitter)."""

from __future__ import annotations

from fplt.analysis.plan_report import (
    PlanReportSections,
    display_markdown,
    split_plan_report,
)

REPORT = """# 2026-27

## GW 13

Free transfers: 1
Hit: 0
Chip: freehit

### Transfers out

| Name | Pos |
| --- | --- |
| Ajayi | DEF |

### Bench

_None_

## GW 14

Free transfers: 2
Hit: 4
Chip: —

### Starting XI

_None_

## Chip windows

allowed=3xc:[21] bboost:[19,21] forced=- no_chip=-

### Decision explain

Baseline XI xPts (keep squad, C×2): —
Planned XI xPts (C×2): 63.87
Net delta (planned − baseline − hit): —

#### Transfers

| Out | In |
| --- | --- |
| Ajayi | Virgil |

#### Constraints touched

- baseline unavailable: no squad satisfies the budget
### Why (fixture / involvement depth)

Act-on week transfers and XI.

### Transfer depth · Ajayi → Virgil
#### Out · Ajayi
| Name | GW |
| --- | ---: |
| Ajayi | 13 |
### Forecast board

PAIR BOARD

#### Starting XI depth

| Name | GW |
| --- | ---: |
| Groß | 13 |
### Forecast board

First-order split.

| Name | xPts |
| --- | ---: |
| Palmer | 6.42 |
"""


def test_split_plan_report_full() -> None:
    sections = split_plan_report(REPORT)
    assert [title for title, _ in sections.horizon] == ["GW 13", "GW 14"]
    assert sections.horizon[0][1].startswith("Free transfers: 1")
    assert "Chip: freehit" in sections.horizon[0][1]
    assert "## GW 14" not in sections.horizon[0][1]
    assert sections.chip_windows == (
        "allowed=3xc:[21] bboost:[19,21] forced=- no_chip=-"
    )
    decision = sections.decision_explain
    assert decision is not None
    assert "Baseline XI xPts (keep squad, C×2): —" in decision
    assert "#### Constraints touched" in decision
    assert "Why" not in decision
    why = sections.why
    assert why is not None
    assert "Transfer depth · Ajayi → Virgil" in why
    assert "PAIR BOARD" in why
    assert "#### Starting XI depth" in why
    board = sections.forecast_board
    assert board is not None
    assert "Palmer" in board
    assert "PAIR BOARD" not in board
    assert not sections.is_empty


def test_split_plan_report_missing_or_blank() -> None:
    assert split_plan_report(None) == PlanReportSections()
    assert split_plan_report("  \n") == PlanReportSections()
    assert split_plan_report("").is_empty


def test_split_plan_report_odd_text_is_empty() -> None:
    odd = "just text\n\n## Something else\n\nbody\n### Unknown\nmore\n"
    assert split_plan_report(odd).is_empty


def test_unknown_headings_end_section_but_deeper_ones_stay() -> None:
    text = (
        "## GW 5\n\nline\n\n### Bench\n\nx\n\n## Extra\n\ndropped\n\n"
        "## Chip windows\n\nallowed=-\n"
    )
    sections = split_plan_report(text)
    assert sections.horizon == (("GW 5", "line\n\n### Bench\n\nx"),)
    assert sections.chip_windows == "allowed=-"


def test_chip_outlook_section_is_kept_with_its_tables() -> None:
    """Regression (bug:workflow): ``## Chip outlook`` was an unknown heading,
    so the This-week page dropped the section the plan run writes."""
    outlook = (
        "**Free Hit (first): held; best forecast week GW17**\n\n"
        "| GW | Gain | Landmark | Status | Threshold |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 14 | 5.9 |  | held | 7.2 |"
    )
    text = (
        "## GW 14\n\nChip: —\n\n## Chip windows\n\nallowed=-\n\n"
        f"## Chip outlook\n\n{outlook}\n\n### Decision explain\n\nx\n"
    )
    sections = split_plan_report(text)
    assert sections.chip_windows == "allowed=-"
    assert sections.chip_outlook == outlook
    assert sections.decision_explain == "x"
    only = split_plan_report(f"## Chip outlook\n\n{outlook}\n")
    assert only.chip_outlook == outlook
    assert not only.is_empty
    assert split_plan_report(REPORT).chip_outlook is None


def test_decision_unavailable_and_no_board() -> None:
    text = "### Decision explain\n\n_Unavailable: boom_\n"
    sections = split_plan_report(text)
    assert sections.decision_explain == "_Unavailable: boom_"
    assert sections.forecast_board is None
    assert sections.horizon == ()


def test_concatenated_reports_keep_every_gw_and_first_other() -> None:
    text = REPORT + "\n" + REPORT.replace("63.87", "99.99")
    sections = split_plan_report(text)
    assert len(sections.horizon) == 4
    assert sections.decision_explain is not None
    assert "63.87" in sections.decision_explain


def test_empty_section_body_is_none() -> None:
    sections = split_plan_report("## Chip windows\n\n### Decision explain\nx\n")
    assert sections.chip_windows is None
    assert sections.decision_explain == "x"


def test_display_markdown_hard_breaks_plain_runs_only() -> None:
    body = "Free transfers: 1\nHit: 0\nChip: —\n\n| a | b |\n| - | - |\n- item\n- two"
    out = display_markdown(body).splitlines()
    assert out[0] == "Free transfers: 1  "
    assert out[1] == "Hit: 0  "
    assert out[2] == "Chip: —"
    assert out[4:] == ["| a | b |", "| - | - |", "- item", "- two"]
    assert display_markdown("") == ""

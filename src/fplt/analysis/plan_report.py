"""Split a plan run's ``report.md`` into named sections for the This-week page.

Pure text helpers (no Streamlit / network / models). The report text written
by ``fplt.optimise.plan.render_report`` plus the explain blocks appended by
``fplt.optimise.explain`` stays the source of truth; this module only slices
it by heading and never recomputes anything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_BOARD = "Forecast board"
_CHIP_SECTIONS = {"Chip windows": "chip", "Chip outlook": "outlook"}


@dataclass(frozen=True)
class PlanReportSections:
    """Named slices of one plan ``report.md``.

    Section bodies exclude their own heading line. Missing sections are
    ``None`` (``horizon`` is empty). Assumes one report per file; a
    concatenated report keeps every GW block but only the first of each
    other section.
    """

    horizon: tuple[tuple[str, str], ...] = ()
    chip_windows: str | None = None
    chip_outlook: str | None = None
    decision_explain: str | None = None
    why: str | None = None
    forecast_board: str | None = None

    @property
    def is_empty(self) -> bool:
        """True when no known section was found."""
        return not self.horizon and not any(
            (
                self.chip_windows,
                self.chip_outlook,
                self.decision_explain,
                self.why,
                self.forecast_board,
            )
        )


def split_plan_report(text: str | None) -> PlanReportSections:
    """Split plan ``report.md`` text into its named sections.

    Keys: ``## GW <n>`` blocks (horizon), ``## Chip windows``, ``## Chip outlook``,
    ``### Decision explain``, ``### Why (...)`` (including every
    ``### Transfer depth`` block and its per-pair forecast boards) and the
    **last** ``### Forecast board`` (the full kept-squad board; earlier ones
    belong to ``why``). Unknown headings at level 1-2 end the current section
    and are dropped; unknown deeper headings stay inside it. Placeholders such
    as the baseline ``—`` pass through verbatim.

    Args:
        text: Raw report markdown; ``None`` or blank gives an empty result.

    Returns:
        ``PlanReportSections`` (all empty for a missing or unrecognised report).
    """
    if text is None or not text.strip():
        return PlanReportSections()
    lines = text.splitlines()
    board_rows = [i for i, line in enumerate(lines) if line.strip() == f"### {_BOARD}"]
    last_board = board_rows[-1] if board_rows else -1
    chunks: list[tuple[str, str, list[str]]] = []
    current: list[str] | None = None
    for index, line in enumerate(lines):
        kind = _kind(line, index == last_board)
        if kind is not None:
            match = _HEADING.match(line)
            title = match.group(2) if match else ""
            current = None if kind == "other" else []
            if current is not None:
                chunks.append((kind, title, current))
        elif current is not None:
            current.append(line)

    def first(kind: str) -> str | None:
        for chunk_kind, _title, body in chunks:
            if chunk_kind == kind:
                return "\n".join(body).strip() or None
        return None

    return PlanReportSections(
        horizon=tuple(
            (title, "\n".join(body).strip())
            for kind, title, body in chunks
            if kind == "gw"
        ),
        chip_windows=first("chip"),
        chip_outlook=first("outlook"),
        decision_explain=first("decision"),
        why=first("why"),
        forecast_board=first("board"),
    )


def display_markdown(body: str) -> str:
    """Make report text render the way the ntfy plain text reads.

    Consecutive plain lines (``Free transfers: 1`` / ``Hit: 0`` ...) would
    merge into one paragraph in markdown, so they get a hard line break.
    Headings, tables and list items are left untouched.

    Args:
        body: A section body from ``PlanReportSections``.

    Returns:
        Markdown safe to pass to ``st.markdown``.
    """
    lines = body.splitlines()
    out: list[str] = []
    for index, line in enumerate(lines):
        nxt = lines[index + 1] if index + 1 < len(lines) else ""
        if _is_plain(line) and _is_plain(nxt):
            line = f"{line}  "
        out.append(line)
    return "\n".join(out)


def _is_plain(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith(("|", "#", "-", "*", ">", "_"))


def _kind(line: str, is_last_board: bool) -> str | None:
    """Classify a heading line as a section start, or ``None`` for body text."""
    match = _HEADING.match(line)
    if match is None:
        return None
    level, title = len(match.group(1)), match.group(2)
    if level <= 2:
        if level == 2 and title.startswith("GW "):
            return "gw"
        if level == 2 and title in _CHIP_SECTIONS:
            return _CHIP_SECTIONS[title]
        return "other"
    if level != 3:
        return None
    if title == "Decision explain":
        return "decision"
    if title.startswith("Why"):
        return "why"
    if title == _BOARD:
        # Only the last board starts a section; earlier ones stay in ``why``.
        return "board" if is_last_board else None
    return None

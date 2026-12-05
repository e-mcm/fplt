"""Render the results tables in ``docs/results.md`` from the register (B2c).

The experiment register (``configs/experiments/register.yaml``) is the single
source of truth for experiment outcomes. ``docs/results.md`` shows it as
markdown tables between two marker comments; ``scripts/render_results.py``
rewrites that block, and a drift test fails when the committed doc and the
register disagree. Prose outside the markers is left alone.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from fplt.schemas.experiment_register import (
    ExperimentRecord,
    ExperimentRegister,
    PromoteWindow,
    WrittenCall,
)

BEGIN_MARKER = "<!-- BEGIN GENERATED: scripts/render_results.py (do not edit) -->"
END_MARKER = "<!-- END GENERATED -->"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DOC = _REPO_ROOT / "docs" / "results.md"


def default_results_doc_path() -> Path:
    """Return the repo-default ``docs/results.md`` path."""
    return _DEFAULT_DOC


def _cell(value: str | None) -> str:
    """Make ``value`` safe for one markdown table cell."""
    if not value:
        return "—"
    return " ".join(value.split()).replace("|", "\\|")


def _window(window: PromoteWindow) -> str:
    seasons = ", ".join(window.seasons) or "?"
    if window.from_gw is None and window.to_gw is None:
        return f"{window.role}: {seasons}"
    gws = f"GW{window.from_gw or '?'}–{window.to_gw or '?'}"
    return f"{window.role}: {seasons} {gws}"


def _doc_link(store_doc: str | None, docs_root: Path) -> str:
    if not store_doc:
        return "—"
    if not (docs_root / store_doc).is_file():
        return f"`{store_doc}` (missing)"
    return f"[{store_doc}]({store_doc})"


def _eval_spec_link(eval_spec: str, *, repo_root: Path | None = None) -> str:
    """Link a written ``eval_spec`` to its YAML (EvalSpec or migrated proposal).

    Migrated single-slot A/Bs (#463) live under ``configs/experiments/proposals/``
    after the EvalSpec file is removed; prefer the live path so results tables
    do not point at deleted configs.
    """
    root = _REPO_ROOT if repo_root is None else repo_root
    eval_rel = f"configs/evals/{eval_spec}.yaml"
    proposal_rel = f"configs/experiments/proposals/{eval_spec}.yaml"
    if (root / eval_rel).is_file():
        rel = eval_rel
    elif (root / proposal_rel).is_file():
        rel = proposal_rel
    else:
        rel = eval_rel
    return f"[`{eval_spec}`](../{rel})"


def _written_row(record_id: str, call: WrittenCall, docs_root: Path) -> str:
    verdict = f"**{call.verdict}**" + (" (provisional)" if call.provisional else "")
    spec = _eval_spec_link(call.eval_spec) if call.eval_spec else call.path
    arms = (
        f"`{call.control}` → `{call.treatment}`"
        if call.control and call.treatment
        else f"`{call.control or call.treatment}`"
        if call.control or call.treatment
        else "—"
    )
    windows = "<br>".join(_cell(_window(w)) for w in call.windows) or "—"
    doc = _doc_link(call.store_doc, docs_root)
    cells = [f"`{record_id}`", call.date, _cell(call.task), verdict, spec, arms]
    return "| " + " | ".join([*cells, windows, doc]) + " |"


def _idea_row(record: ExperimentRecord) -> str:
    decided = record.decided_at.date().isoformat() if record.decided_at else None
    cells = [
        f"`{record.id}`",
        f"**{record.status}**",
        f"`{record.spec}`",
        _cell(record.experiment_id),
        _cell(decided),
        _cell(record.reason),
    ]
    return "| " + " | ".join(cells) + " |"


def render_results_tables(
    register: ExperimentRegister, docs_root: Path | None = None
) -> str:
    """Render the register's written calls and idea rows as markdown.

    Args:
        register: Loaded ``ExperimentRegister``.
        docs_root: Folder ``store_doc`` paths are relative to (default
            ``docs/``). A doc that does not exist there is shown as missing
            rather than as a broken link.

    Returns:
        Markdown (no markers, trailing newline): a verdict count line, the
        written-calls table, provisional reasons, and the runner-lifecycle
        table of idea rows. Records keep register order.
    """
    root = default_results_doc_path().parent if docs_root is None else docs_root
    written = [(r.id, r.written) for r in register.entries if r.written is not None]
    ideas = [r for r in register.entries if r.spec is not None]
    counts = Counter(call.verdict for _, call in written)
    summary = ", ".join(f"{n} {verdict}" for verdict, n in sorted(counts.items()))
    lines = [
        "### Written calls",
        "",
        f"{len(written)} written call(s): {summary or 'none'}.",
        "",
    ]
    if written:
        lines += [
            "| Experiment | Date | Task | Verdict | EvalSpec / path "
            "| Control → treatment | Windows | Doc |",
            "|---|---|---|---|---|---|---|---|",
            *(_written_row(record_id, call, root) for record_id, call in written),
            "",
        ]
    lines += ["### Provisional calls", ""]
    lines += [
        f"- `{record_id}`: {_cell(call.provisional_reason)}"
        for record_id, call in written
        if call.provisional
    ] or ["None."]
    lines += ["", "### Runner lifecycle (idea rows)", ""]
    if ideas:
        lines += [
            "| Idea | Status | Spec | Experiment | Decided | Reason |",
            "|---|---|---|---|---|---|",
            *(_idea_row(r) for r in ideas),
        ]
    else:
        lines.append("No idea rows yet.")
    return "\n".join(lines) + "\n"


def splice_generated(doc: str, generated: str) -> str:
    """Replace the text between the markers in ``doc`` with ``generated``.

    Args:
        doc: Current ``docs/results.md`` text.
        generated: ``render_results_tables`` output.

    Returns:
        The updated document text.

    Raises:
        ValueError: The markers are missing, repeated or out of order.
    """
    if doc.count(BEGIN_MARKER) != 1 or doc.count(END_MARKER) != 1:
        raise ValueError("results doc needs exactly one BEGIN and one END marker")
    head, rest = doc.split(BEGIN_MARKER)
    if END_MARKER not in rest:
        raise ValueError("results doc END marker comes before BEGIN")
    _, tail = rest.split(END_MARKER)
    return f"{head}{BEGIN_MARKER}\n\n{generated}\n{END_MARKER}{tail}"


__all__ = [
    "BEGIN_MARKER",
    "END_MARKER",
    "default_results_doc_path",
    "render_results_tables",
    "splice_generated",
]

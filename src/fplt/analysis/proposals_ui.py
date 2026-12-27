"""Proposals panel shaping for the Experiments UI (#451).

Joins local weekly briefs (gap rows) with YAML specs under
``configs/experiments/proposals/``. Prefer ``load_proposal_spec``;
soft-parse incomplete trees so the page still renders.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import polars as pl
import yaml

from fplt.loop.ideas import load_proposal_spec
from fplt.schemas.loop_brief import BriefGap, LoopBrief
from fplt.utils.frames import require_dataframe

PROPOSALS_COLUMNS: dict[str, pl.DataType] = {
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "gap_id": pl.Utf8(),
    "kind": pl.Utf8(),
    "component": pl.Utf8(),
    "approx_ev": pl.Float64(),
    "rank": pl.Int64(),
    "spec": pl.Utf8(),
    "summary": pl.Utf8(),
    "validation": pl.Utf8(),
    "est_gha_minutes": pl.Float64(),
}

_SKIP_NAMES = frozenset(
    {"register.yaml", "register.yml", "_template.yaml", "_template.yml"}
)


def proposals_panel_frame(
    briefs: Sequence[LoopBrief],
    specs: Sequence[Mapping[str, Any]],
) -> pl.DataFrame:
    """Build the proposals table (gaps × matching specs).

    Args:
        briefs: Loaded ``LoopBrief`` values (local post_gw runs).
        specs: Parsed experiment-spec summaries from
            ``scan_experiment_specs`` (``path``, ``gap_id``, …).

    Returns:
        One row per gap–spec link (plus orphan specs / gaps without specs).
    """
    by_gap: dict[str, list[Mapping[str, Any]]] = {}
    for spec in specs:
        gap = str(spec.get("gap_id") or "").strip()
        if not gap:
            continue
        by_gap.setdefault(gap, []).append(spec)

    rows: list[dict[str, Any]] = []
    seen_gaps: set[str] = set()
    for brief in briefs:
        for gap in brief.citable:
            seen_gaps.add(gap.gap_id)
            matches = by_gap.get(gap.gap_id, [])
            if not matches:
                rows.append(_gap_row(brief, gap, spec=None))
                continue
            for spec in matches:
                rows.append(_gap_row(brief, gap, spec=spec))

    for gap_id, matches in by_gap.items():
        if gap_id in seen_gaps:
            continue
        for spec in matches:
            rows.append(
                {
                    "season": None,
                    "gw": None,
                    "gap_id": gap_id,
                    "kind": None,
                    "component": None,
                    "approx_ev": None,
                    "rank": None,
                    "spec": spec.get("path"),
                    "summary": spec.get("summary"),
                    "validation": spec.get("validation", "unknown"),
                    "est_gha_minutes": spec.get("est_gha_minutes"),
                }
            )

    if not rows:
        return pl.DataFrame(schema=PROPOSALS_COLUMNS)
    frame = pl.DataFrame(rows, schema=PROPOSALS_COLUMNS)
    return require_dataframe(frame.sort(["season", "gw", "rank"], nulls_last=True))


def scan_experiment_specs(repo_root: Path) -> list[dict[str, Any]]:
    """Scan ``configs/experiments/**/*.y{a,}ml`` into proposal-spec rows.

    Expands each file's ``gap_ids`` into one row per gap. Skips
    ``register.yaml`` and ``_template.yaml``.

    Args:
        repo_root: Repository root (contains ``configs/``).

    Returns:
        Dicts with ``path``, ``gap_id``, ``summary``, ``validation``,
        ``est_gha_minutes`` (from ``est_cost_minutes``).
    """
    root = repo_root / "configs" / "experiments"
    if not root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    paths = sorted({*root.rglob("*.yaml"), *root.rglob("*.yml")})
    for path in paths:
        if path.name in _SKIP_NAMES:
            continue
        rel = path.relative_to(repo_root).as_posix()
        rows.extend(_parse_spec_file(path, rel=rel))
    return rows


def _parse_spec_file(path: Path, *, rel: str) -> list[dict[str, Any]]:
    try:
        proposal = load_proposal_spec(path)
    except (OSError, ValueError) as exc:
        return _soft_parse_spec(path, rel=rel, load_error=exc)

    summary = proposal.hypothesis.strip()
    cost = float(proposal.est_cost_minutes)
    return [
        {
            "path": rel,
            "gap_id": gap_id,
            "summary": summary,
            "validation": "ok",
            "est_gha_minutes": cost,
        }
        for gap_id in proposal.gap_ids
        if gap_id.strip()
    ]


def _soft_parse_spec(
    path: Path, *, rel: str, load_error: Exception
) -> list[dict[str, Any]]:
    """Fallback when ``ProposalSpec`` validation fails (incomplete WIP YAML)."""
    try:
        loaded_raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return [
            {
                "path": rel,
                "gap_id": None,
                "summary": None,
                "validation": f"invalid:{type(exc).__name__}",
                "est_gha_minutes": None,
            }
        ]
    if not isinstance(loaded_raw, dict):
        return [
            {
                "path": rel,
                "gap_id": None,
                "summary": None,
                "validation": "invalid:not_mapping",
                "est_gha_minutes": None,
            }
        ]
    loaded = cast(dict[str, Any], loaded_raw)
    gap_ids = _coerce_gap_ids(loaded)
    summary_raw = (
        loaded.get("hypothesis") or loaded.get("summary") or loaded.get("question")
    )
    summary = None if summary_raw is None else str(summary_raw).strip()
    est = loaded.get("est_cost_minutes", loaded.get("est_gha_minutes"))
    try:
        est_f = None if est is None else float(est)
    except (TypeError, ValueError):
        est_f = None
    validation = f"invalid:{type(load_error).__name__}"
    if not gap_ids:
        return [
            {
                "path": rel,
                "gap_id": None,
                "summary": summary,
                "validation": validation,
                "est_gha_minutes": est_f,
            }
        ]
    # Incomplete WIP YAML is listed for visibility but not Runnable.
    return [
        {
            "path": rel,
            "gap_id": gap_id,
            "summary": summary,
            "validation": validation,
            "est_gha_minutes": est_f,
        }
        for gap_id in gap_ids
    ]


def _coerce_gap_ids(loaded: Mapping[str, Any]) -> list[str]:
    raw = loaded.get("gap_ids", loaded.get("gap_id"))
    if raw is None:
        return []
    if isinstance(raw, str):
        cleaned = raw.strip()
        return [cleaned] if cleaned else []
    if isinstance(raw, list):
        out: list[str] = []
        for item in cast(list[object], raw):
            text = str(item).strip()
            if text:
                out.append(text)
        return out
    return []


def _gap_row(
    brief: LoopBrief, gap: BriefGap, *, spec: Mapping[str, Any] | None
) -> dict[str, Any]:
    return {
        "season": brief.season,
        "gw": brief.gw,
        "gap_id": gap.gap_id,
        "kind": gap.kind,
        "component": gap.component,
        "approx_ev": float(gap.approx_ev),
        "rank": int(gap.rank),
        "spec": None if spec is None else spec.get("path"),
        "summary": None if spec is None else spec.get("summary"),
        "validation": "no_spec" if spec is None else spec.get("validation", "unknown"),
        "est_gha_minutes": None if spec is None else spec.get("est_gha_minutes"),
    }


__all__ = [
    "PROPOSALS_COLUMNS",
    "proposals_panel_frame",
    "scan_experiment_specs",
]

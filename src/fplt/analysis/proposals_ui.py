"""Proposals panel shaping for the Experiments UI (#451).

Joins local weekly briefs (gap rows) with YAML specs under
``configs/experiments/``. Pure helpers — I/O callers pass loaded briefs and
repo-root paths.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import polars as pl
import yaml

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
        One row per gap (plus orphan specs with unknown gaps).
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
        for gap in brief.gaps:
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
    """Scan ``configs/experiments/**/*.yaml`` into proposal-spec rows.

    Args:
        repo_root: Repository root (contains ``configs/``).

    Returns:
        Dicts with ``path``, ``gap_id``, ``summary``, ``validation``,
        ``est_gha_minutes``.
    """
    root = repo_root / "configs" / "experiments"
    if not root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.yaml")):
        rel = path.relative_to(repo_root).as_posix()
        rows.append(_parse_spec_file(path, rel=rel))
    for path in sorted(root.rglob("*.yml")):
        rel = path.relative_to(repo_root).as_posix()
        rows.append(_parse_spec_file(path, rel=rel))
    return rows


def _parse_spec_file(path: Path, *, rel: str) -> dict[str, Any]:
    try:
        loaded_raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return {
            "path": rel,
            "gap_id": None,
            "summary": None,
            "validation": f"invalid:{type(exc).__name__}",
            "est_gha_minutes": None,
        }
    if not isinstance(loaded_raw, dict):
        return {
            "path": rel,
            "gap_id": None,
            "summary": None,
            "validation": "invalid:not_mapping",
            "est_gha_minutes": None,
        }
    loaded = cast(dict[str, Any], loaded_raw)
    gap_id = loaded.get("gap_id")
    summary = (
        loaded.get("summary") or loaded.get("hypothesis") or loaded.get("question")
    )
    est = loaded.get("est_gha_minutes")
    if gap_id is None or not str(gap_id).strip():
        validation = "invalid:missing_gap_id"
    else:
        validation = "ok"
    try:
        est_f = None if est is None else float(est)
    except (TypeError, ValueError):
        est_f = None  # soft: ignore bad cost estimates
    return {
        "path": rel,
        "gap_id": None if gap_id is None else str(gap_id).strip(),
        "summary": None if summary is None else str(summary).strip(),
        "validation": validation,
        "est_gha_minutes": est_f,
    }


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

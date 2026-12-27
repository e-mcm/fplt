"""Phone-friendly experiment summary (ntfy body + self-contained HTML report).

Reads a finished experiment's published artifacts (``manifest.json``,
``results/{arm_metrics,screen,paired}.parquet``, ``results/verdict.json``,
``logs/timing.json``) from the local mirror of ``fplt-lab`` and renders:

* a short plain-text body (<= ``TEXT_MAX_BYTES``; ntfy caps a message at 4096
  bytes) with an aligned per-arm table, and
* one HTML file with no external assets (mobile-first, light/dark) holding the
  full tables.

Every artifact is optional: a missing or unreadable one is listed under
``missing`` and the rest still renders. Output is deterministic for a given set
of artifacts (no wall-clock stamp) so a re-render matches the stored report.
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import ValidationError

from fplt.backtest.decision_engine import load_frozen_decision
from fplt.backtest.exp_decide import frozen_eval_gate
from fplt.backtest.exp_run import (
    STAGE1_METRIC_CANDIDATES,
    ScreenMetric,
    screen_candidates_with_gate,
    screen_metric_from_gates,
    stage1_metric_key,
)
from fplt.backtest.signal_screen import DEFAULT_FDR_ALPHA
from fplt.schemas.experiment_results import ArmMetricsSchema, PairedMetricsSchema
from fplt.schemas.manifests import ExperimentManifest, ExperimentVerdict
from fplt.schemas.two_stage_screening import TwoStageScreenSchema
from fplt.store.experiments import experiment_dir, load_experiment_manifest
from fplt.utils.frames import require_dataframe
from fplt.utils.logging import redact_text

logger = logging.getLogger(__name__)

TEXT_MAX_BYTES = 3500
_LABEL_W = 14
_CONTROL = "control"


@dataclass(frozen=True)
class ArmLine:
    """One arm's scores and the rule that eliminated it."""

    arm: str
    label: str
    role: str
    values: dict[str, float]  # "stage/metric" -> value
    effect: float | None  # stage-1 control - arm (positive = better)
    p: float | None
    q: float | None
    stage2_effect: float | None
    out: str


@dataclass(frozen=True)
class ExperimentReport:
    """Everything the renderers need for one experiment."""

    experiment_id: str
    spec: str
    question: str
    overall: str | None
    stopped_at: str | None
    reason: str | None
    selected_arm: str | None
    primary: str | None  # the stage-1 "stage/metric" key
    arms: tuple[ArmLine, ...]
    paired: tuple[dict[str, object], ...]
    gates: tuple[str, ...]
    runtime_s: float | None
    minutes: float | None
    n_sims: str | None
    missing: tuple[str, ...]
    hint: str


@dataclass(frozen=True)
class RenderedReport:
    """Rendered outputs: ntfy body text and the HTML page."""

    text: str
    html: str


def _read_frame(path: Path, schema: Any, missing: list[str]) -> pl.DataFrame | None:
    """Load ``path`` through ``schema``; record a miss instead of raising."""
    if not path.is_file():
        missing.append(path.name)
        return None
    try:
        return require_dataframe(schema.validate(pl.read_parquet(path)))
    except Exception as exc:  # noqa: BLE001 - a bad artifact must not stop the report
        logger.warning("exp report: unreadable %s: %s", path.name, type(exc).__name__)
        missing.append(f"{path.name} (unreadable)")
        return None


def _declared_screen_metric(manifest: ExperimentManifest) -> ScreenMetric | None:
    """Stage-1 screen metric from the manifest's frozen DecisionSpec, if any.

    Proposal experiments freeze the proposal gates under ``gates["decision"]``.
    Comparison / ab manifests without a DecisionSpec return ``None`` so the
    phone report keeps the ``STAGE1_METRIC_CANDIDATES`` fallback.
    """
    if not manifest.gates:
        return None
    try:
        decision = load_frozen_decision(manifest.gates)
    except (ValueError, TypeError, ValidationError):
        return None
    return screen_metric_from_gates(decision.gates)


def _primary_key(
    arm_metrics: pl.DataFrame | None,
    screen_metric: ScreenMetric | None = None,
    candidates: Sequence[ScreenMetric] | None = None,
) -> str | None:
    """Stage-1 metric key: declared gate first, else the candidate order."""
    if arm_metrics is None:
        if screen_metric is not None:
            stage, metric = screen_metric
            return f"{stage}/{metric}"
        return None
    return stage1_metric_key(arm_metrics, screen_metric, candidates)


def _screened_key(
    arm_metrics: pl.DataFrame | None,
    manifest: ExperimentManifest,
    verdict: ExperimentVerdict | None,
) -> str | None:
    """Stage-1 metric key the run recorded in its verdict.

    Verdicts from before ``screen_metric`` was recorded fall back to the frozen
    DecisionSpec's stage-1 gate, then to the shared candidates with the screen a
    frozen EvalSpec ``gate:`` implies first, as ``fplt exp run`` orders them.
    """
    if verdict is not None and verdict.screen_metric is not None:
        return verdict.screen_metric
    try:
        gate = frozen_eval_gate(manifest)
    except (ValueError, TypeError):
        gate = None
    candidates = screen_candidates_with_gate(STAGE1_METRIC_CANDIDATES, gate)
    return _primary_key(arm_metrics, _declared_screen_metric(manifest), candidates)


def _arm_values(arm_metrics: pl.DataFrame | None) -> dict[str, dict[str, float]]:
    """Map arm -> ``stage/metric`` -> first value (sorted by window)."""
    out: dict[str, dict[str, float]] = {}
    if arm_metrics is None or arm_metrics.is_empty():
        return out
    ordered = arm_metrics.sort("window").unique(
        subset=["arm", "stage", "metric"], keep="first", maintain_order=True
    )
    for row in ordered.iter_rows(named=True):
        if row["value"] is not None and math.isfinite(row["value"]):
            out.setdefault(row["arm"], {})[f"{row['stage']}/{row['metric']}"] = float(
                row["value"]
            )
    return out


def _out_text(row: dict[str, object] | None, selected: str | None, arm: str) -> str:
    """Name the gate/rule that eliminated ``arm`` (or that it survived)."""
    if row is None:
        return "no screen row"
    stage_reason = row["stop_reason"]
    if stage_reason == "control":
        return "control"
    if stage_reason == "baseline":
        return "baseline (readout only)"
    effect, p, q = row["stage1_effect"], row["stage1_p"], row["stage1_q"]
    if stage_reason == "stage1_fail":
        if p is None:
            return "S1: no p-value"
        if isinstance(effect, float) and effect <= 0.0:
            return "S1: not better than control"
        return f"S1: q {q:.2f} > {DEFAULT_FDR_ALPHA}" if isinstance(q, float) else "S1"
    if stage_reason == "stage2_cap":
        return "S1 ok; cut by stage-2 cap"
    if stage_reason == "stage1_guardrail":
        return "S1 ok; guardrail metric clearly worse"
    return "S2: selected" if arm == selected else "S2: not selected"


def _gate_lines(verdict: ExperimentVerdict | None) -> tuple[str, ...]:
    """One short line per verdict gate dict (keys are optional)."""
    if verdict is None:
        return ()
    lines: list[str] = []
    for gate in verdict.gates:
        head = f"{gate.get('stage', '?')} {gate.get('status', '?')}"
        reason = gate.get("reason")
        lines.append(f"{head}: {reason}" if reason else head)
    return tuple(lines)


def _runtime_s(root: Path) -> float | None:
    """Total seconds from ``logs/timing.json`` when present and sane."""
    path = root / "logs" / "timing.json"
    try:
        total = json.loads(path.read_text(encoding="utf-8")).get("total_s")
        return float(total) if total is not None else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _hint(
    overall: str | None, stopped_at: str | None, arms: tuple[ArmLine, ...]
) -> str:
    """Short 'what to do next' line."""
    treated = [a for a in arms if a.role not in (_CONTROL, "baseline")]
    if overall is None:
        return "No verdict.json: the run is incomplete; check the workflow log."
    if overall == "keep":
        return "KEEP: review summary.md, then open the promotion PR."
    if overall == "inert":
        return (
            "INERT: the arms cannot differ (coverage 0 or identical predictions); "
            "fix the lever's input before re-running."
        )
    if treated and all(a.p is None for a in treated) and stopped_at == "stage1":
        best = max(
            (a for a in treated if a.effect is not None),
            default=None,
            key=lambda a: a.effect or 0.0,
        )
        has_gain = best is not None and (best.effect or 0.0) > 0.0
        lead = (
            f" Best raw effect: {best.arm} {best.effect:+.4f}."
            if best is not None and has_gain
            else ""
        )
        return (
            "Stage 1 had no p-values (one paired observation per arm), so it "
            "cannot pass any arm; the revert is not evidence the arms are worse."
            + lead
            + " Screen on per-GW series before discarding."
        )
    if overall == "revert":
        return "REVERT: no arm cleared the gates; reject the idea or change the lever."
    return "INCONCLUSIVE: effect unclear; widen the window or add arms."


def build_report(
    data_dir: Path,
    experiment_id: str,
    *,
    spec: str | None = None,
    minutes: float | None = None,
) -> ExperimentReport:
    """Assemble an ``ExperimentReport`` from the local experiment mirror.

    Tables are validated with ``ArmMetricsSchema`` / ``TwoStageScreenSchema`` /
    ``PairedMetricsSchema``. Optional artifacts that are absent or unreadable
    are listed in ``missing`` rather than raised.

    Args:
        data_dir: Local data root holding ``experiments/exp=<id>/``.
        experiment_id: Finished experiment.
        spec: Spec name for the header (default: the manifest flavour).
        minutes: Wall-clock minutes the run consumed, when known.

    Returns:
        The report model.

    Raises:
        FileNotFoundError: The experiment manifest is missing.
    """
    manifest: ExperimentManifest = load_experiment_manifest(data_dir, experiment_id)
    root = experiment_dir(data_dir, experiment_id)
    results = root / "results"
    missing: list[str] = []
    arm_metrics = _read_frame(
        results / "arm_metrics.parquet", ArmMetricsSchema, missing
    )
    screen = _read_frame(results / "screen.parquet", TwoStageScreenSchema, missing)
    paired = _read_frame(results / "paired.parquet", PairedMetricsSchema, [])
    verdict = None
    vpath = results / "verdict.json"
    try:
        verdict = ExperimentVerdict.model_validate_json(vpath.read_text("utf-8"))
    except (OSError, ValueError):
        missing.append("verdict.json")
    values = _arm_values(arm_metrics)
    primary = _screened_key(arm_metrics, manifest, verdict)
    screen_rows = (
        {r["arm"]: r for r in screen.iter_rows(named=True)}
        if screen is not None
        else {}
    )
    selected = verdict.selected_arm if verdict else None
    lines: list[ArmLine] = []
    for a in manifest.arms:
        row = screen_rows.get(a.arm)
        lines.append(
            ArmLine(
                arm=a.arm,
                label=a.spec_label,
                role=a.role,
                values=values.get(a.arm, {}),
                effect=row["stage1_effect"] if row else None,
                p=row["stage1_p"] if row else None,
                q=row["stage1_q"] if row else None,
                stage2_effect=row["stage2_effect"] if row else None,
                out=_out_text(row, selected, a.arm),
            )
        )
    arms = tuple(lines)
    sims = (
        f"{manifest.stage1_n_sims}/{manifest.production_n_sims}"
        if manifest.stage1_n_sims
        else None
    )
    paired_rows = tuple(paired.iter_rows(named=True)) if paired is not None else ()
    return ExperimentReport(
        experiment_id=experiment_id,
        spec=Path(spec).stem if spec else manifest.flavour,
        question=manifest.question,
        overall=verdict.overall if verdict else None,
        stopped_at=verdict.stopped_at if verdict else None,
        reason=verdict.reason if verdict else None,
        selected_arm=selected,
        primary=primary,
        arms=arms,
        paired=paired_rows,
        gates=_gate_lines(verdict),
        runtime_s=_runtime_s(root),
        minutes=minutes,
        n_sims=sims,
        missing=tuple(missing),
        hint=_hint(
            verdict.overall if verdict else None,
            verdict.stopped_at if verdict else None,
            arms,
        ),
    )


def _num(value: float | None, digits: int = 4, *, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _delta(report: ExperimentReport, arm: ArmLine, key: str) -> float | None:
    ctrl = next((a for a in report.arms if a.role == _CONTROL), None)
    if ctrl is None or key not in arm.values or key not in ctrl.values:
        return None
    return arm.values[key] - ctrl.values[key]


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "~"


_LABEL_BREAKS = "[=_"


def _short_arm_labels(arms: list[str]) -> dict[str, str]:
    """Map arm labels to short, still-distinct labels for the phone table.

    Strips the prefix shared by every label (cut at a ``[``, ``=`` or ``_``
    boundary so tokens stay whole) and a shared trailing ``]``. Labels that
    would collapse to duplicates or empty strings keep their full text, so a
    clipped column can no longer show identical-looking rows.
    """
    if len(arms) < 2:
        return {arm: arm for arm in arms}
    prefix = os.path.commonprefix(arms)
    cut = max((prefix.rfind(ch) for ch in _LABEL_BREAKS), default=-1) + 1
    shorts = [arm[cut:] for arm in arms]
    if all(label.endswith("]") for label in shorts):
        shorts = [label[:-1] for label in shorts]
    if any(not label for label in shorts) or len(set(shorts)) != len(shorts):
        return {arm: arm for arm in arms}
    return dict(zip(arms, shorts, strict=True))


def _runtime_line(report: ExperimentReport) -> str:
    parts: list[str] = []
    if report.runtime_s is not None:
        parts.append(f"{report.runtime_s / 60:.1f} min compute")
    if report.minutes is not None:
        parts.append(f"{report.minutes:.0f} min job")
    if report.n_sims:
        parts.append(f"n_sims {report.n_sims}")
    return ", ".join(parts)


def _text_lines(report: ExperimentReport, max_arms: int, max_other: int) -> list[str]:
    verdict = (report.overall or "no verdict").upper()
    lines = [
        f"{verdict} {report.spec}",
        report.experiment_id,
        f"stopped: {report.stopped_at or 'n/a'}; "
        f"reason: {_clip(report.reason or 'n/a', 100)}",
    ]
    key = report.primary
    if key is None:
        lines.append("no stage-1 metrics available")
    else:
        lines += [f"stage-1 metric {key} (lower=better; d=arm-control)"]
        lines.append(f"{'arm':<{_LABEL_W}} {'value':>7} {'d':>8} {'p':>5}  out")
        shown = sorted(
            report.arms,
            key=lambda a: (a.role != _CONTROL, _delta(report, a, key) or 0.0),
        )
        names = _short_arm_labels([a.arm for a in report.arms if a.role != _CONTROL])
        for a in shown[:max_arms]:
            d = None if a.role == _CONTROL else _delta(report, a, key)
            lines.append(
                f"{_clip(names.get(a.arm, a.arm), _LABEL_W):<{_LABEL_W}} "
                f"{_num(a.values.get(key), 4):>7} "
                f"{('-' if d is None else _num(d, 4, signed=True)):>8} "
                f"{('-' if a.role == _CONTROL else _num(a.p, 3)):>5}  {a.out}"
            )
        if len(shown) > max_arms:
            lines.append(f"... +{len(shown) - max_arms} more arms (see report)")
        others = sorted({k for a in report.arms for k in a.values} - {key})
        for other in others[:max_other]:
            cells = [
                f"{_clip(names.get(a.arm, a.arm), 10)} "
                f"{_num(_delta(report, a, other), 4, signed=True)}"
                for a in shown
                if a.role != _CONTROL and other in a.values
            ]
            if cells:
                lines.append(f"{other} d: " + "; ".join(cells[:max_arms]))
    s2 = [a for a in report.arms if a.stage2_effect is not None]
    for a in s2[:max_arms]:
        lines.append(f"stage2 {a.arm}: {_num(a.stage2_effect, 4, signed=True)}")
    lines += [f"gate {g}" for g in report.gates[:4]]
    if runtime := _runtime_line(report):
        lines.append(runtime)
    if report.missing:
        lines.append("missing: " + ", ".join(report.missing))
    lines.append("next: " + report.hint)
    return lines


def render_text(report: ExperimentReport, *, max_bytes: int = TEXT_MAX_BYTES) -> str:
    """Render the ntfy body, shrinking until it fits ``max_bytes`` (UTF-8).

    Args:
        report: Report model.
        max_bytes: Hard cap (ntfy allows 4096).

    Returns:
        Aligned monospace-safe text; never longer than ``max_bytes`` bytes.
    """
    text = ""
    for max_arms, max_other in ((12, 4), (8, 2), (6, 0), (3, 0)):
        text = "\n".join(_text_lines(report, max_arms, max_other)) + "\n"
        if len(text.encode()) <= max_bytes:
            return text
    return text.encode()[: max_bytes - 4].decode(errors="ignore") + "\n..."


_CSS = (
    ":root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--ok:#0a7d33;--bad:#b3261e}"
    "@media(prefers-color-scheme:dark){:root{--bg:#121212;--fg:#eee;--mut:#9a9a9a;"
    "--line:#333;--ok:#5fd080;--bad:#ff8a80}}"
    "body{margin:0;padding:16px;background:var(--bg);color:var(--fg);"
    "font:15px/1.45 system-ui,sans-serif}h1{font-size:1.2rem;margin:0 0 4px}"
    "h2{font-size:1rem;margin:20px 0 6px}.mut{color:var(--mut);font-size:.85rem}"
    ".w{overflow-x:auto}table{border-collapse:collapse;font-size:.85rem;"
    "font-variant-numeric:tabular-nums}th,td{padding:4px 8px;border-bottom:"
    "1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,"
    "td:first-child,td.l{text-align:left}.keep{color:var(--ok)}.revert{color:var(--bad)}"
)


def _table(head: list[str], rows: Iterable[list[str]]) -> str:
    e = html.escape
    out = [
        "<div class=w><table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>"
    ]
    for row in rows:
        cells = "".join(
            f"<td{' class=l' if i == len(row) - 1 and i > 0 else ''}>{e(c)}</td>"
            for i, c in enumerate(row)
        )
        out.append(f"<tr>{cells}</tr>")
    return "".join(out) + "</table></div>"


def render_html(report: ExperimentReport) -> str:
    """Render the self-contained mobile-first HTML report (no external assets).

    Args:
        report: Report model.

    Returns:
        A complete HTML document; every dynamic string is HTML-escaped.
    """
    e = html.escape
    keys = sorted(
        {k for a in report.arms for k in a.values},
        key=lambda k: (k != report.primary, k),
    )
    cls = e((report.overall or "").lower())
    label = e((report.overall or "no verdict").upper())
    mut = (
        f"{e(report.experiment_id)}<br>"
        f"stopped: {e(report.stopped_at or 'n/a')}"
        f" &middot; reason: {e(report.reason or 'n/a')}"
    )
    if report.primary:
        mut += f"<br>stage-1 metric: {e(report.primary)}"
    parts = [
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>{e(report.spec)} {e(report.experiment_id)}</title>"
        f"<style>{_CSS}</style></head><body>",
        f"<h1><span class={cls}>{label}</span> {e(report.spec)}</h1>",
        f"<div class=mut>{mut}</div>",
        f"<p>{e(report.question)}</p><p><b>Next:</b> {e(report.hint)}</p>",
        "<h2>Arms (value, d = arm - control)</h2>",
        _table(
            ["arm", *[f"{k}" for k in keys], "effect", "p", "q", "out"],
            (
                [
                    a.arm,
                    *[
                        _num(a.values.get(k))
                        + (
                            ""
                            if a.role == _CONTROL or _delta(report, a, k) is None
                            else f" ({_num(_delta(report, a, k), 4, signed=True)})"
                        )
                        for k in keys
                    ],
                    _num(a.effect, 4, signed=True),
                    _num(a.p, 3),
                    _num(a.q, 3),
                    a.out,
                ]
                for a in report.arms
            ),
        ),
    ]
    if report.paired:
        parts += [
            "<h2>Paired (stage 2 / decision level)</h2>",
            _table(
                ["arm", "window", "metric", "diff", "ci lo", "ci hi", "p"],
                (
                    [
                        str(r["treatment_arm"]),
                        str(r["window"]),
                        str(r["metric"]),
                        _num(r["diff"], 4, signed=True),  # type: ignore[arg-type]
                        _num(r["ci_lo"], 4, signed=True),  # type: ignore[arg-type]
                        _num(r["ci_hi"], 4, signed=True),  # type: ignore[arg-type]
                        _num(r["p"], 3),  # type: ignore[arg-type]
                    ]
                    for r in report.paired
                ),
            ),
        ]
    if report.gates:
        parts.append(
            "<h2>Gates</h2><ul>"
            + "".join(f"<li>{e(g)}</li>" for g in report.gates)
            + "</ul>"
        )
    parts.append(
        f"<h2>Run</h2><div class=mut>{e(_runtime_line(report) or 'n/a')}</div>"
    )
    if report.missing:
        parts.append(
            f"<p class=mut>Missing artifacts: {e(', '.join(report.missing))}</p>"
        )
    return "".join(parts) + "</body></html>\n"


def render_report(
    report: ExperimentReport, *, secrets: Iterable[str] = ()
) -> RenderedReport:
    """Render text and HTML, redacting ``secrets`` and credential-like values.

    Args:
        report: Report model.
        secrets: Known secret strings to scrub (via ``redact_text``).

    Returns:
        ``RenderedReport`` with both outputs.
    """
    keep = tuple(secrets)
    return RenderedReport(
        text=redact_text(render_text(report), secrets=keep),
        html=redact_text(render_html(report), secrets=keep),
    )


def safe_render_report(
    data_dir: Path,
    experiment_id: str,
    *,
    spec: str | None = None,
    minutes: float | None = None,
    secrets: Iterable[str] = (),
) -> RenderedReport | None:
    """Build and render, returning ``None`` (and a warning) on any failure.

    ``fplt exp publish`` calls this so a rendering bug never fails a publish.

    Args:
        data_dir: Local data root.
        experiment_id: Finished experiment.
        spec: Spec name for the header.
        minutes: Job minutes, when known.
        secrets: Strings to redact from the output.

    Returns:
        The rendered report, or ``None`` when anything raised.
    """
    try:
        return render_report(
            build_report(data_dir, experiment_id, spec=spec, minutes=minutes),
            secrets=secrets,
        )
    except Exception as exc:  # noqa: BLE001 - must never fail the caller
        logger.warning("exp report render failed: %s", type(exc).__name__)
        return None


__all__ = [
    "TEXT_MAX_BYTES",
    "ArmLine",
    "ExperimentReport",
    "RenderedReport",
    "build_report",
    "render_html",
    "render_report",
    "render_text",
    "safe_render_report",
]

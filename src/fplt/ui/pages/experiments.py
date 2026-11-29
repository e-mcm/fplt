"""Experiments page: results list + experiment detail (#450).

Read-only. Proposals / Run button / queue land in #451.
"""

from __future__ import annotations

import polars as pl
import streamlit as st

from fplt.analysis.experiments import (
    ExperimentSnapshot,
    arms_diff_frame,
    cumulative_ci_frame,
    experiments_catalog_frame,
    filter_experiments_catalog,
    format_effect_ci,
    headline_effect,
    holdout_paired_frame,
    stage1_detail_frame,
    timing_phases_frame,
)
from fplt.ui.data import DashboardStore
from fplt.ui.renderers import Renderer, get_renderer


def render(store: DashboardStore | None = None) -> None:
    """Lay out the experiments results list and selected detail.

    Args:
        store: Optional adapter (tests inject a fixture-backed instance).
    """
    source = store if store is not None else DashboardStore.from_settings()
    st.title("Experiments")
    st.caption(f"Read-only · data_dir=`{source.data_dir}` · localhost only · no writes")

    snapshots = source.experiment_snapshots()
    catalog = experiments_catalog_frame(snapshots)
    table = get_renderer("table")

    st.subheader("Results")
    if catalog.is_empty():
        st.write("No experiments under `experiments/` yet.")
        return

    filtered = _apply_filters(catalog)
    _show_table(table(filtered))

    by_id = {snap.manifest.experiment_id: snap for snap in snapshots}
    choices = filtered["experiment_id"].to_list()
    if not choices:
        st.info("No experiments match the current filters.")
        return

    selected = st.selectbox("Detail", choices, index=0)
    snap = by_id.get(str(selected))
    if snap is None:
        st.warning(f"Experiment `{selected}` is no longer on disk.")
        return
    _render_detail(snap, table)


def _apply_filters(catalog: pl.DataFrame) -> pl.DataFrame:
    verdicts = sorted({str(v) for v in catalog["verdict"].drop_nulls().to_list() if v})
    components = sorted(
        {str(v) for v in catalog["component"].drop_nulls().to_list() if v}
    )
    gws = sorted(
        {int(v) for v in catalog["gw"].drop_nulls().to_list() if v is not None}
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        verdict = st.selectbox("Verdict", ["(any)", *verdicts], index=0)
    with col2:
        component = st.selectbox("Component", ["(any)", *components], index=0)
    with col3:
        gw_labels = ["(any)", *[str(gw) for gw in gws]]
        gw_pick = st.selectbox("GW", gw_labels, index=0)
    return filter_experiments_catalog(
        catalog,
        verdict=None if verdict == "(any)" else str(verdict),
        component=None if component == "(any)" else str(component),
        gw=None if gw_pick == "(any)" else int(gw_pick),
    )


def _render_detail(snap: ExperimentSnapshot, table: Renderer) -> None:
    manifest = snap.manifest
    st.subheader(manifest.experiment_id)
    verdict = "—" if snap.verdict is None else snap.verdict.overall
    effect, ci_lo, ci_hi = headline_effect(snap)
    stop = _stop_label(snap)
    cost_s = "—" if snap.timing is None else f"{float(snap.timing.total_s):.1f}s"

    st.markdown(
        f"**Verdict:** `{verdict}` · **Effect:** "
        f"`{format_effect_ci(effect, ci_lo, ci_hi)}` · **Stopped:** `{stop}` · "
        f"**Cost:** `{cost_s}` · **Status:** `{snap.status.label}`"
    )

    st.markdown("### Hypothesis")
    st.write(manifest.question)
    st.markdown("### Evidence")
    st.caption(
        "Brief gap rows link here once proposals land (#451). "
        f"Gap id: `{snap.gap or '—'}`."
    )

    st.markdown("### Arms")
    _show_table(table(arms_diff_frame(manifest)))

    st.markdown("### Stage 1 (screen + metrics)")
    stage1 = stage1_detail_frame(snap.arm_metrics, snap.screen)
    if stage1.is_empty():
        st.write("No stage-1 metrics / `screen.parquet` yet.")
    else:
        _show_table(table(stage1))

    st.markdown("### Stage 2 (paired diffs)")
    if snap.paired.is_empty():
        st.write("No `paired.parquet` yet.")
    else:
        _show_table(table(snap.paired))

    cum = cumulative_ci_frame(snap.per_unit)
    if not cum.is_empty():
        st.markdown("### Cumulative CI")
        try:
            fig = get_renderer("cumulative_ci")(cum)
            st.plotly_chart(  # pyright: ignore[reportUnknownMemberType]
                fig, use_container_width=True
            )
        except KeyError:
            _show_table(table(cum))

    holdout = holdout_paired_frame(snap.paired)
    st.markdown("### Holdout")
    if holdout.is_empty():
        st.write("No holdout window rows in paired results.")
    else:
        _show_table(table(holdout))

    st.markdown("### Verdict reason")
    if snap.verdict is None:
        st.write("No `verdict.json` yet.")
    else:
        st.write(f"Overall: `{snap.verdict.overall}`")
        if snap.verdict.gates:
            _show_table(table(pl.DataFrame(snap.verdict.gates)))

    st.markdown("### Summary")
    if snap.report_md is None:
        st.write("No `report.md` / `summary.md` yet.")
    else:
        st.markdown(snap.report_md)

    st.markdown("### Timings")
    phases = timing_phases_frame(snap.timing)
    if phases.is_empty():
        st.write("No `logs/timing.json` yet.")
    else:
        try:
            fig = get_renderer("timing_stacked_bar")(phases)
            st.plotly_chart(  # pyright: ignore[reportUnknownMemberType]
                fig, use_container_width=True
            )
        except Exception:  # noqa: BLE001 — AppTest / missing plotly
            _show_table(table(phases))


def _stop_label(snap: ExperimentSnapshot) -> str:
    if snap.screen.is_empty():
        return "—"
    treatments = snap.screen.filter(pl.col("stop_stage") != "control")
    pick = treatments if not treatments.is_empty() else snap.screen
    return str(pick["stop_stage"][0])


def _show_table(frame: object) -> None:
    """Display a polars frame; Streamlit stubs are incomplete under pyright."""
    st.dataframe(frame, hide_index=True)  # pyright: ignore[reportUnknownMemberType]

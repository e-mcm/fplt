"""Experiments page: proposals, queue, results list + detail (#450 / #451).

Read-only data plane; Run dispatches via the owner's local ``gh`` login
(localhost only).
"""

from __future__ import annotations

from pathlib import Path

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
from fplt.analysis.proposals_ui import proposals_panel_frame, scan_experiment_specs
from fplt.loop.challenger import (
    PRODUCTION_RELPATH,
    build_challenger_pr_bundle,
    build_gh_pr_create_argv,
)
from fplt.ui.data import DashboardStore
from fplt.ui.experiment_dispatch import (
    DEFAULT_REF,
    dispatch_experiment,
    list_experiment_workflow_runs,
    queue_rows,
)
from fplt.ui.renderers import Renderer, get_renderer
from fplt.utils.process import run_command


def render(
    store: DashboardStore | None = None,
    *,
    repo_root: Path | None = None,
) -> None:
    """Lay out proposals, queue, results list, and selected detail.

    Args:
        store: Optional adapter (tests inject a fixture-backed instance).
        repo_root: Repo root for ``configs/experiments`` (tests inject).
    """
    source = store if store is not None else DashboardStore.from_settings()
    root = repo_root if repo_root is not None else Path.cwd()
    st.title("Experiments")
    st.caption(
        f"Localhost only · data_dir=`{source.data_dir}` · "
        "Run uses the owner's `gh` login · no remote UI"
    )

    table = get_renderer("table")
    _render_proposals(source, root, table)
    _render_context_pack(source)
    _render_queue(table)

    snapshots = source.experiment_snapshots()
    catalog = experiments_catalog_frame(snapshots)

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


def _render_proposals(source: DashboardStore, repo_root: Path, table: Renderer) -> None:
    st.subheader("Proposals")
    briefs = source.loop_briefs()
    specs = scan_experiment_specs(repo_root)
    panel = proposals_panel_frame(briefs, specs)
    if panel.is_empty():
        st.write(
            "No brief gaps or `configs/experiments/*.yaml` specs yet. "
            "Pull a post_gw brief or add a proposal YAML."
        )
        return
    _show_table(table(panel))

    options = _runnable_specs(panel)
    if not options:
        st.caption("No validated specs available to Run.")
        return

    pick = st.selectbox("Spec to run", options, index=0, key="exp_run_spec")
    if st.button("Run", type="primary", key="exp_run_button"):
        result = dispatch_experiment(str(pick), ref=DEFAULT_REF)
        if result.ok:
            st.success(f"Dispatched `{pick}` on ref=`{DEFAULT_REF}`.")
            if result.stdout:
                st.code(result.stdout)
        else:
            st.error(
                f"Dispatch failed (exit {result.returncode}): "
                f"{result.stderr or result.stdout or 'see `gh` login / workflow'}"
            )
            st.code(" ".join(result.argv))


def _render_context_pack(source: DashboardStore) -> None:
    """Show the pulled idea-generation context pack with copy and download."""
    st.subheader("Context pack")
    packs = list(source.loop_context_packs())
    if not packs:
        st.write(
            "No context pack pulled yet. Run `fplt loop context --season S --gw N` "
            "or `fplt data pull --experiments`."
        )
        return
    labels = [f"{ctx.season} GW{ctx.gw}" for ctx, _ in reversed(packs)]
    pick = st.selectbox("Context pack GW", labels, index=0, key="ctx_pack_gw")
    ctx, md = packs[len(packs) - 1 - labels.index(str(pick))]
    if ctx.holdout_excluded:
        st.warning("Holdout season: outcome sections are intentionally empty.")
    st.caption(f"run=`{ctx.run_id}` · {len(md.encode('utf-8'))} bytes of markdown")
    st.code(md, language="markdown")  # built-in copy button
    st.download_button(
        "Download context.json",
        ctx.model_dump_json(indent=2),
        file_name=f"context_{ctx.season}_gw{ctx.gw}.json",
        mime="application/json",
        key="ctx_pack_download",
    )
    st.download_button(
        "Download context.md",
        md,
        file_name=f"context_{ctx.season}_gw{ctx.gw}.md",
        mime="text/markdown",
        key="ctx_pack_download_md",
    )


def _runnable_specs(panel: pl.DataFrame) -> list[str]:
    """Unique spec paths whose validation status starts with ``ok``."""
    if panel.is_empty() or "spec" not in panel.columns:
        return []
    ok = panel.filter(
        pl.col("spec").is_not_null() & pl.col("validation").str.starts_with("ok")
    )
    return list(dict.fromkeys(str(p) for p in ok["spec"].to_list() if p))


def _render_queue(table: Renderer) -> None:
    st.subheader("Queue / running")
    runs = list_experiment_workflow_runs(limit=20)
    rows = queue_rows(runs)
    if not rows:
        st.write(
            "No workflow runs listed (missing `gh`, empty queue, or "
            "`experiment.yml` not yet on the default remote)."
        )
        return
    _show_table(table(pl.DataFrame(rows)))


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
        "Gap rows from the weekly brief appear in Proposals above. "
        f"Linked gap id: `{snap.gap or '—'}`."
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
        _render_approve_challenger(snap)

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


def _render_approve_challenger(snap: ExperimentSnapshot) -> None:
    """Show Approve-as-challenger when verdict is keep (localhost ``gh``)."""
    if snap.verdict is None or snap.verdict.overall.strip().lower() != "keep":
        return
    st.markdown("### Approve as challenger")
    st.caption(
        "Opens a PR that fills the `#391` challenger slot in "
        f"`{PRODUCTION_RELPATH}` (owner `gh` login; localhost only)."
    )
    if not st.button(
        "Approve as challenger",
        type="primary",
        key=f"approve_challenger_{snap.manifest.experiment_id}",
    ):
        return
    prod_path = Path.cwd() / PRODUCTION_RELPATH
    if not prod_path.is_file():
        st.error(f"Missing `{PRODUCTION_RELPATH}` under cwd=`{Path.cwd()}`.")
        return
    try:
        bundle = build_challenger_pr_bundle(
            snap.manifest,
            prod_path.read_text(encoding="utf-8"),
            screen=snap.screen,
            verdict=snap.verdict.overall,
            selected_arm=snap.verdict.selected_arm,
        )
    except ValueError as exc:
        st.error(f"Cannot build challenger PR: {exc}")
        return
    st.code(bundle.body)
    argv = build_gh_pr_create_argv(title=bundle.title, body=bundle.body)
    try:
        completed = run_command(argv, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        st.error(f"`gh` missing: {exc}")
        st.info(
            "Apply the YAML locally, push a branch, then re-run with `gh` logged in."
        )
        st.code(bundle.production_yaml)
        return
    if completed.returncode == 0:
        st.success(f"Opened challenger PR for `{bundle.experiment_id}`.")
        if completed.stdout:
            st.code(completed.stdout.strip())
    else:
        st.warning(
            "PR create needs a pushed branch with the YAML change. "
            "Showing head `production.yaml` and argv for local apply."
        )
        st.code(bundle.production_yaml)
        st.code(" ".join(argv))
        if completed.stderr:
            st.code(completed.stderr.strip())


def _show_table(frame: object) -> None:
    """Display a polars frame; Streamlit stubs are incomplete under pyright."""
    st.dataframe(frame, hide_index=True)  # pyright: ignore[reportUnknownMemberType]

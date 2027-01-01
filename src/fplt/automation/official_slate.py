"""Official T−90m slate and light mid-week fingerprint runs (#346 / #374).

Implements the B12 caller contract on ``ProductionOps.official_slate``:
one predict per distinct ModelSpec (longest horizon), one plan per
decision line, then ``finalize_official_checkpoint``. Writes ``points_pmf`` /
``points_pmf_gw`` on official predict runs from ``sample()`` draws.

#346: uses a pulled curated ``build_id`` (never ``build_from_staged`` /
never ``raw/``). Run manifests carry ``fp`` + ``build_id``; skip-if-done is
decided by the caller via ``runs/by_fp/``.

#374 (AGENTS.md §7): non-checkpoint fingerprint runs are ``kind=adhoc``,
``purpose=fingerprint`` — predict + plan for the **primary line only**,
no PMF, pushed to ``fplt-lab``, with a ``runs/by_fp/`` index entry. Kind is
part of ``fp`` so these do not collide with official T−90m reuse.

#389: ``shadow_predict`` lines run after pointers are written — predict-only
``kind=official``, no plan / PMF / pointer, fingerprint skip-if-done, and
failures alert without failing the decision slate.

F6 (design §5.2, step 30): both slates are gated on the declared sources
(``fplt.automation.slate_gate``) before predicting. The official slate fails
on a primary gap and drops a failing candidate (raising after the rest); a
fingerprint run whose primary fails the gate is skipped with a WARNING.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import polars as pl

from fplt.automation.checkpoints import list_official_gw_outputs
from fplt.automation.notify import notify_recommendation
from fplt.automation.ops_data import (
    LineFpDecision,
    decisions_for_slate,
    pull_required_tables,
    push_fp_index,
    record_line_run,
    safe_entry_state_digest,
    tables_for_slate,
)
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.automation.slate_gate import (
    SlateInputError,
    check_slate,
    gate_decision_lines,
)
from fplt.backtest.predict_live import component_builder_for, fit_or_load_predictor
from fplt.backtest.produce_ledger import n_sims_of
from fplt.backtest.walk_forward import allowed_seasons, horizon_for, ledger_rows
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.contracts import SampledPointsPredictor
from fplt.models.pipeline_spec import PolicyChips
from fplt.models.predictions import require_scored_predictions
from fplt.models.spec import load_model_specs
from fplt.optimise.chip_gate import chip_hold_gate_config_path
from fplt.optimise.chip_windows import HOLD_GATE_ARMS, TERMINAL_VALUE_ARMS
from fplt.optimise.decisions import resolve_squad_state, run_plan
from fplt.optimise.state import SquadState
from fplt.optimise.wildcard_hold import wildcard_hold_config_path
from fplt.schemas.manifests import BuildManifest, RunKind, RunMode
from fplt.settings import Settings, get_settings
from fplt.store.builds import load_build_manifest
from fplt.store.fingerprint import fit_fingerprint, last_completed_gw
from fplt.store.official import (
    LineRunPair,
    finalize_official_checkpoint,
    official_checkpoint_dir,
)
from fplt.store.points_pmf import points_pmf_tables_from_sample
from fplt.store.push import load_run_manifest, maybe_push_official
from fplt.store.runs import write_predict_run
from fplt.types import GWKey
from fplt.utils.timing import timed_phase

_FINGERPRINT_PURPOSE = "fingerprint"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OfficialCheckpointResult:
    """Outcome of one ``run_official_checkpoint`` call.

    Attributes:
        season: Season of the deadline.
        gw: Gameweek of the deadline.
        checkpoint: Checkpoint label (default ``T-90m``).
        pairs: Per-line predict/plan run ids written to pointers.
        checkpoint_dir: Local ``official/.../checkpoint=…`` directory.
        build_id: Curated build id attached to the predict runs.
        shadow_predict_run_ids: Line → predict run id for ``shadow_predict``
            lines that completed (#389); empty when none or all skipped/failed.
        shadow_predict_failures: ``(line, error)`` for non-blocking failures.
    """

    season: str
    gw: int
    checkpoint: str
    pairs: tuple[LineRunPair, ...]
    checkpoint_dir: Path
    build_id: str
    shadow_predict_run_ids: tuple[tuple[str, str], ...] = ()
    shadow_predict_failures: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ShadowPredictResult:
    """Outcome of one ``run_shadow_predicts`` call (#389).

    Attributes:
        build_id: Curated build id used for predicts.
        run_ids: ``(line, predict_run_id)`` pairs that succeeded or were
            reused via fingerprint skip.
        failures: ``(line, error)`` for models that raised; never fails the
            decision slate.
    """

    build_id: str
    run_ids: tuple[tuple[str, str], ...]
    failures: tuple[tuple[str, str], ...]


def ensure_slate_runs(
    data_dir: Path,
    ops: ProductionOps,
    key: GWKey,
    *,
    settings: Settings | None = None,
    chip_arm: str | None = None,
    build_id: str | None = None,
    prod_tag: str | None = None,
    decisions: list[LineFpDecision] | None = None,
    checkpoint: str | None = None,
    now: datetime | None = None,
    slate: Literal["official", "fingerprint"] = "official",
    lines: tuple[OfficialLine, ...] | None = None,
) -> tuple[str, tuple[LineRunPair, ...]]:
    """Fit/predict/plan for the slate; write ``by_fp``; do not touch official/.

    ``slate="official"`` (checkpoints / ``run_now``): full lines, ``kind=official``,
    points PMF, longest predict horizon per spec.

    ``slate="fingerprint"`` (#374): primary line only, ``kind=adhoc``,
    ``purpose=fingerprint``, no PMF, primary plan only, predicted at the
    longest covered horizon of the primary spec's decision lines
    (``fingerprint_predict_horizons``); pushed to lab via
    ``maybe_push_run``. Mid-week ticks call this so a light run exists before
    T−90m; checkpoints call ``run_official_checkpoint`` instead. The
    fingerprint slate is gated here (``background``): a primary that fails
    the gate returns no pairs and writes nothing, so the next tick retries.
    ``run_official_checkpoint`` gates the official slate and passes the
    lines that may run as ``lines``.

    Every plan uses the chip policy in ``ops.pipeline.policy.chips`` (arm,
    force-play, hold-gate file); ``chip_arm`` overrides the arm only.

    Returns:
        ``(build_id, pairs)``.

    Raises:
        ValueError: ``slate="fingerprint"`` with a non-``None`` checkpoint.
    """
    if slate == "fingerprint" and checkpoint is not None:
        raise ValueError("fingerprint slate must not set checkpoint")
    cfg = get_settings() if settings is None else settings
    moment = datetime.now(UTC) if now is None else now
    chips = _resolved_chips(ops, chip_arm)
    run_kind: RunKind = "adhoc" if slate == "fingerprint" else "official"
    write_pmf = slate == "official"
    if slate == "fingerprint":
        lines = (ops.primary_line(),)
        purpose = _FINGERPRINT_PURPOSE
    elif lines is None:
        lines = ops.decision_lines()
        purpose = None
    else:
        purpose = None
    predict_horizons: dict[str, int] = {}
    for line in lines:
        predict_horizons[line.spec] = max(
            predict_horizons.get(line.spec, 0), line.horizon
        )
    cp_label: str | None = checkpoint
    resolved_build_id = resolve_build_id(data_dir, build_id)
    build = load_build_manifest(data_dir, resolved_build_id)
    logger.info(
        "official_slate: slate=%s build_id=%s key=%s predicts=%s lines=%s",
        slate,
        resolved_build_id,
        key,
        predict_horizons,
        [line.line for line in lines],
    )

    slate_decisions = decisions
    if slate_decisions is None:
        slate_decisions = decisions_for_slate(
            ops,
            build,
            key,
            data_dir=data_dir,
            prod_tag=prod_tag,
            squad_digest=safe_entry_state_digest(cfg),
            kind=run_kind,
            lines=lines,
        )
    by_line = {item.line: item for item in slate_decisions}

    pull_required_tables(
        data_dir,
        resolved_build_id,
        tables_for_slate(ops, lines=lines),
        settings=cfg,
    )
    if slate == "fingerprint":
        gate = check_slate(
            data_dir, ops, key, mode="background", checkpoint="adhoc", lines=lines
        )
        if not gate.runnable():
            return resolved_build_id, ()
        predict_horizons = fingerprint_predict_horizons(
            PITData(DataStore(data_dir)).view(key), ops, key
        )

    predict_ids: dict[str, str] = {}
    for spec_name, horizon in predict_horizons.items():
        reused = _reuse_predict_id(spec_name, slate_decisions)
        if reused is not None:
            predict_ids[spec_name] = reused
            continue
        line_fp = next(
            item.predict_fp for item in slate_decisions if item.spec_name == spec_name
        )
        predict_ids[spec_name] = slate_predict(
            data_dir,
            spec_name,
            key=key,
            horizon=horizon,
            checkpoint=cp_label,
            build_id=resolved_build_id,
            fp=line_fp,
            prod_tag=prod_tag,
            build=build,
            kind=run_kind,
            purpose=purpose,
            write_pmf=write_pmf,
        )
        push_fp_index(data_dir, line_fp, settings=cfg)

    view = PITData(DataStore(data_dir)).view(key)
    resolved = resolve_squad_state(view, event=key.gw, as_of_gw=key.gw)
    pairs: list[LineRunPair] = []
    for line in lines:
        decision = by_line[line.line]
        reusable = (
            decision.skip
            and decision.plan_run_id is not None
            and _plan_run_matches_line(data_dir, decision.plan_run_id, line)
        )
        if reusable and decision.plan_run_id is not None:
            plan_id = decision.plan_run_id
        else:
            plan_id = _slate_plan(
                data_dir,
                line,
                key=key,
                parent_run_id=predict_ids[line.spec],
                checkpoint=cp_label,
                squad=resolved.state,
                squad_source=resolved.source,
                chips=chips,
                build_id=resolved_build_id,
                fp=decision.plan_fp,
                prod_tag=prod_tag,
                kind=run_kind,
                purpose=purpose,
            )
            push_fp_index(data_dir, decision.plan_fp, settings=cfg)
            record_line_run(data_dir, line.line, now=moment)
        pairs.append(
            LineRunPair(
                line=line.line,
                role=line.role,
                squad_mode=line.squad_mode,
                predict_run_id=predict_ids[line.spec],
                plan_run_id=plan_id,
            )
        )
    return resolved_build_id, tuple(pairs)


def _plan_run_matches_line(data_dir: Path, run_id: str, line: OfficialLine) -> bool:
    """Whether a reusable plan run was made for ``line`` (#380).

    Before #380 every line sharing a spec had the same plan fingerprint, so an
    index entry could point a v4_h5 pointer at the v4_h3 plan. A reused plan
    must carry the same ``line`` and ``plan_horizon``; when the manifest is
    not available locally the index entry is trusted (fps now include line).
    """
    try:
        manifest = load_run_manifest(data_dir, run_id)
    except FileNotFoundError:
        return True
    ok = manifest.line in (None, line.line) and manifest.plan_horizon in (
        None,
        line.horizon,
    )
    if not ok:
        logger.warning(
            "official_slate: not reusing plan %s for line=%s horizon=%s "
            "(manifest line=%s horizon=%s); re-planning",
            run_id,
            line.line,
            line.horizon,
            manifest.line,
            manifest.plan_horizon,
        )
    return ok


def run_official_checkpoint(
    data_dir: Path,
    ops: ProductionOps,
    key: GWKey,
    *,
    settings: Settings | None = None,
    chip_arm: str | None = None,
    build_id: str | None = None,
    prod_tag: str | None = None,
    decisions: list[LineFpDecision] | None = None,
    now: datetime | None = None,
    checkpoint: str | None = None,
    apply_primary: bool | None = None,
    notify: bool = True,
) -> OfficialCheckpointResult:
    """Run the official slate against a curated build, finalize, and push.

    Args:
        data_dir: Local data root (staged tables hydrated from the build).
        ops: Production config (lines + predict groups).
        key: Deadline being finalized (upcoming GW).
        settings: Optional settings for bucket push.
        chip_arm: Chip arm override for each plan (default ``None``:
            ``ops.pipeline.policy.chips.arm``).
        build_id: Curated build id (#346). Required — callers pull/hydrate
            first. When omitted, falls back to ``status/curated/latest.json``.
        prod_tag: Moving ops tag for fingerprints / manifests.
        decisions: Optional precomputed skip-if-done decisions. When every
            line is ``skip``, predict/plan runs are reused and only pointers
            are written (``run_now`` still gets a fresh ``manual-*`` pointer).
        now: Clock for throttle recording.
        checkpoint: Override checkpoint id (default ``T-90m``; ``run_now``
            passes ``manual-<UTC stamp>``).
        apply_primary: Write ``applied.json`` for the primary line. Defaults
            to True for ``T-90m`` and False for ``manual-*`` previews.
        notify: Send the slate-gate and ``shadow_predict`` alerts.

    The slate is gated first (F6, ``slate_gate.check_slate``, ``official``).
    Lines already pointed at this checkpoint (an earlier attempt) are left
    out, so a retry after a candidate gap re-runs only the missing lines.

    Returns:
        Paths and run ids for the written checkpoint.

    Raises:
        SlateInputError: The primary failed the gate (nothing written but
            markers), or a candidate did (raised after the rest of the slate,
            pointers and shadow lines included).
        ValueError: A predict model cannot ``sample`` for points PMFs, or
            ``build_id`` cannot be resolved.
        OfficialExistsError: Pointers for this checkpoint already exist.
        FileNotFoundError: Build manifest or required tables are missing.
    """
    cfg = get_settings() if settings is None else settings
    _, _, default_cp = ops.official_slate()
    cp = default_cp if checkpoint is None else checkpoint
    write_applied = (
        (not cp.startswith("manual-")) if apply_primary is None else apply_primary
    )
    resolved_build_id = resolve_build_id(data_dir, build_id)
    pointed, marked = _checkpoint_state(data_dir, key, cp, cfg)
    todo = tuple(line for line in ops.decision_lines() if line.line not in pointed)
    pull_required_tables(
        data_dir, resolved_build_id, tables_for_slate(ops, lines=todo), settings=cfg
    )
    gate = check_slate(
        data_dir,
        ops,
        key,
        mode="official",
        checkpoint=cp,
        lines=todo,
        settings=cfg,
        notify=notify,
        now=now,
        already_marked=marked,
    )
    pairs: tuple[LineRunPair, ...] = ()
    if gate.runnable():
        _, pairs = ensure_slate_runs(
            data_dir,
            ops,
            key,
            settings=cfg,
            chip_arm=chip_arm,
            build_id=resolved_build_id,
            prod_tag=prod_tag,
            decisions=decisions,
            checkpoint=cp,
            now=now,
            lines=gate.runnable(),
        )
        finalize_official_checkpoint(
            data_dir,
            season=key.season,
            gw=key.gw,
            pairs=list(pairs),
            checkpoint=cp,
            apply_primary=write_applied
            and any(pair.role == "primary" for pair in pairs),
        )
    cp_dir = official_checkpoint_dir(
        data_dir, season=key.season, gw=key.gw, checkpoint=cp
    )
    if cp_dir.is_dir():
        maybe_push_official(
            data_dir,
            season=key.season,
            gw=key.gw,
            checkpoint=cp,
            settings=cfg,
        )
    # #389: shadow_predict after pointers — never blocks / fails the slate.
    shadow = run_shadow_predicts(
        data_dir,
        ops,
        key,
        settings=cfg,
        build_id=resolved_build_id,
        prod_tag=prod_tag,
        checkpoint=cp,
        now=now,
        notify=notify,
    )
    if gate.failures:
        raise SlateInputError(key, gate.failures)
    return OfficialCheckpointResult(
        season=key.season,
        gw=key.gw,
        checkpoint=cp,
        pairs=pairs,
        checkpoint_dir=cp_dir,
        build_id=resolved_build_id,
        shadow_predict_run_ids=shadow.run_ids,
        shadow_predict_failures=shadow.failures,
    )


def _checkpoint_state(
    data_dir: Path, key: GWKey, checkpoint: str, settings: Settings
) -> tuple[frozenset[str], frozenset[str]]:
    """Lines already pointed and already marked at ``checkpoint``.

    Read from the data bucket listing (local tree without one), so a fresh
    runner's retry neither re-writes a pointer nor a marker the bucket holds.
    """
    listing = list_official_gw_outputs(data_dir, key, settings=settings)

    def _lines(kind: str) -> frozenset[str]:
        prefix = f"checkpoint={checkpoint}/{kind}="
        return frozenset(
            path[len(prefix) : -len(".json")]
            for path in listing
            if path.startswith(prefix) and path.endswith(".json")
        )

    return _lines("line"), _lines("slate_failed")


def run_shadow_predicts(
    data_dir: Path,
    ops: ProductionOps,
    key: GWKey,
    *,
    settings: Settings | None = None,
    build_id: str | None = None,
    prod_tag: str | None = None,
    decisions: list[LineFpDecision] | None = None,
    checkpoint: str | None = "T-90m",
    now: datetime | None = None,
    notify: bool = True,
) -> ShadowPredictResult:
    """Run ``shadow_predict`` lines: predict-only, no plan / PMF / pointer.

    Call after the decision slate's pointers are written so a failure here
    cannot leave T−90m incomplete (#389). Each model is fingerprinted
    (skip-if-done); exceptions are logged (and optionally ntfy'd) without
    raising.

    Args:
        data_dir: Local data root.
        ops: Production config (``shadow_predict_lines``).
        key: Upcoming deadline GW.
        settings: Optional settings for pull / notify.
        build_id: Curated build id (#346).
        prod_tag: Moving ops tag for fingerprints / manifests.
        decisions: Optional precomputed predict-only skip decisions.
        checkpoint: Label recorded on predict manifests (default ``T-90m``).
        now: Clock for throttle recording.
        notify: When True, ntfy each failure.

    Returns:
        Succeeded / reused run ids and per-line failure messages.
    """
    cfg = get_settings() if settings is None else settings
    moment = datetime.now(UTC) if now is None else now
    lines = ops.shadow_predict_lines()
    if not lines:
        if build_id is not None:
            return ShadowPredictResult(build_id=build_id, run_ids=(), failures=())
        try:
            empty_build = resolve_build_id(data_dir, None)
        except ValueError:
            empty_build = ""
        return ShadowPredictResult(build_id=empty_build, run_ids=(), failures=())

    resolved_build_id = resolve_build_id(data_dir, build_id)
    build = load_build_manifest(data_dir, resolved_build_id)
    predict_horizons = ops.shadow_predict_groups()
    slate_decisions = decisions
    if slate_decisions is None:
        slate_decisions = decisions_for_slate(
            ops,
            build,
            key,
            data_dir=data_dir,
            prod_tag=prod_tag,
            kind="official",
            lines=lines,
            predict_only=True,
        )
    pull_required_tables(
        data_dir,
        resolved_build_id,
        tables_for_slate(ops, lines=lines),
        settings=cfg,
    )

    predict_ids: dict[str, str] = {}
    run_ids: list[tuple[str, str]] = []
    failures: list[tuple[str, str]] = []
    for line in lines:
        decision = next(item for item in slate_decisions if item.line == line.line)
        try:
            with timed_phase(f"shadow_predict/{line.line}"):
                if line.spec in predict_ids:
                    predict_id = predict_ids[line.spec]
                else:
                    reused = _reuse_predict_id(line.spec, slate_decisions)
                    if reused is not None:
                        predict_id = reused
                    else:
                        predict_id = slate_predict(
                            data_dir,
                            line.spec,
                            key=key,
                            horizon=predict_horizons[line.spec],
                            checkpoint=checkpoint,
                            build_id=resolved_build_id,
                            fp=decision.predict_fp,
                            prod_tag=prod_tag,
                            build=build,
                            kind="official",
                            purpose=(
                                f"shadow_predict {checkpoint} {line.line} "
                                f"{key.season} gw{key.gw}"
                            ),
                            write_pmf=False,
                        )
                        push_fp_index(data_dir, decision.predict_fp, settings=cfg)
                    predict_ids[line.spec] = predict_id
                record_line_run(data_dir, line.line, now=moment)
            run_ids.append((line.line, predict_id))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            logger.exception(
                "official_slate: shadow_predict failed line=%s spec=%s",
                line.line,
                line.spec,
            )
            failures.append((line.line, message))
            if notify:
                notify_recommendation(
                    cfg,
                    f"fplt shadow_predict {line.line}",
                    (
                        f"shadow_predict {line.line} ({line.spec}) failed for "
                        f"{key.season} gw{key.gw}: {message}"
                    ),
                    priority="4",
                )
    return ShadowPredictResult(
        build_id=resolved_build_id,
        run_ids=tuple(run_ids),
        failures=tuple(failures),
    )


def resolve_build_id(data_dir: Path, build_id: str | None) -> str:
    """Return ``build_id``, else the build named by ``status/curated/latest.json``.

    Raises:
        ValueError: ``build_id`` is ``None`` and the curated pointer is missing.
    """
    if build_id is not None:
        return build_id
    from fplt.automation.curate import load_curated_latest

    pointer = load_curated_latest(data_dir)
    if pointer is not None:
        return pointer.build_id
    raise ValueError(
        "run_official_checkpoint requires build_id (#346); "
        "status/curated/latest.json is also missing"
    )


def fingerprint_predict_horizons(
    view: PITView, ops: ProductionOps, key: GWKey
) -> dict[str, int]:
    """Return the fingerprint slate's predict horizon for the primary spec.

    The fingerprint slate plans the primary line only, but chip timing reads
    every forecast week past the plan horizon, so it predicts as far as the
    official slate would: the longest horizon of a decision line on the
    primary's spec whose predict inputs cover it (the F4 check,
    ``gate_decision_lines``). A line whose inputs fall short does not stretch
    the predict, as on the official slate. A primary-horizon predict left
    Triple Captain forced on the last forecast week (GW21, 2026-27).

    Args:
        view: Unscoped view at ``key``'s deadline.
        ops: Production ops.
        key: Deadline the slate predicts.

    Returns:
        ``{primary spec: horizon}``.
    """
    primary = ops.primary_line()
    same_spec = tuple(
        line for line in ops.decision_lines() if line.spec == primary.spec
    )
    reach = gate_decision_lines(view, ops, key, lines=same_spec)
    failed = {item.line.line for item in reach.failures}
    horizons = [line.horizon for line in same_spec if line.line not in failed]
    return {primary.spec: max([primary.horizon, *horizons])}


def _reuse_predict_id(spec_name: str, decisions: list[LineFpDecision]) -> str | None:
    matching = [item for item in decisions if item.spec_name == spec_name]
    if not matching:
        return None
    if all(item.skip and item.predict_run_id for item in matching):
        return matching[0].predict_run_id
    return None


def slate_predict(
    data_dir: Path,
    model_name: str,
    *,
    key: GWKey,
    horizon: int,
    checkpoint: str | None,
    build_id: str,
    fp: str,
    prod_tag: str | None,
    build: BuildManifest,
    kind: RunKind,
    purpose: str | None,
    write_pmf: bool,
    mode: RunMode = "live",
    cutoff: datetime | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Fit/load, predict, write a slate run (official PMF or light fingerprint).

    ``cutoff`` rewinds the PIT view to an earlier instant than ``key``'s
    deadline; post-GW replay (#40) passes T−90m with ``mode="backtest"`` and
    ``source=replay`` ``tags``. Live slate runs leave all three at defaults.
    """
    with timed_phase("predict"):
        specs = load_model_specs()
        if model_name not in specs:
            raise ValueError(f"unknown model spec {model_name!r}")
        spec = specs[model_name]
        store = DataStore(data_dir)
        pit = PITData(store)
        seasons = allowed_seasons(key, spec.train_window.seasons_back)
        view = pit.view(key).within_seasons(seasons)
        if cutoff is not None:
            view = view.rewind(key, cutoff)
        completed = last_completed_gw(store.read("gameweeks"))
        fit_fp = fit_fingerprint(spec=spec, build=build, last_completed=completed)
        model = fit_or_load_predictor(data_dir, spec, key, view, fit_fp=fit_fp)
        predicted = model.predict(view, horizon_for(key, horizon))
        require_scored_predictions(predicted, model_name)
        rows = ledger_rows(predicted, view, key, mode)
        deadline_utc = store.deadline(key)
        pmf_builder = None
        # Baseline decision lines (e.g. ep_next_h3, #391) are not
        # SampledPointsPredictor — skip PMF rather than fail the slate.
        if write_pmf and isinstance(model, SampledPointsPredictor):
            n_sims = n_sims_of(spec) or 100
            pmf_builder = _pmf_builder(
                model,
                view,
                as_of=key,
                deadline_utc=deadline_utc,
                horizon=horizon,
                n_sims=n_sims,
            )
        if purpose is not None:
            predict_purpose = purpose
        else:
            predict_purpose = (
                f"official {checkpoint} {spec.name} {key.season} gw{key.gw}"
            )
        run = write_predict_run(
            data_dir,
            spec=spec,
            as_of=key,
            deadline_utc=deadline_utc,
            horizon=horizon,
            frame=rows,
            kind=kind,
            checkpoint=checkpoint,
            purpose=predict_purpose,
            components_for_run_id=component_builder_for(
                model, view, as_of=key, deadline_utc=deadline_utc, horizon=horizon
            ),
            points_pmf_for_run_id=pmf_builder,
            build_id=build_id,
            fp=fp,
            prod_tag=prod_tag,
            mode=mode,
            tags=tags,
        )
    logger.info(
        "official_slate: predict run_id=%s kind=%s spec=%s fp=%s",
        run.run_id,
        kind,
        model_name,
        fp[:12],
    )
    return run.run_id


def _resolved_chips(ops: ProductionOps, chip_arm: str | None) -> PolicyChips:
    """Return the slate's chip policy: the config's, or it with ``chip_arm``.

    An override to an arm without a hold gate (not in ``HOLD_GATE_ARMS``)
    drops the config's hold-gate file, and one without terminal values (not
    in ``TERMINAL_VALUE_ARMS``) drops its Wildcard hold file.

    Raises:
        ValidationError: ``chip_arm`` is not a known arm.
    """
    chips = ops.pipeline.policy.chips
    if chip_arm is None or chip_arm == chips.arm:
        return chips
    hold_gate = chips.hold_gate if chip_arm in HOLD_GATE_ARMS else None
    wildcard_hold = chips.wildcard_hold if chip_arm in TERMINAL_VALUE_ARMS else None
    return PolicyChips.model_validate(
        {
            **chips.model_dump(),
            "arm": chip_arm,
            "hold_gate": hold_gate,
            "wildcard_hold": wildcard_hold,
        }
    )


def _slate_plan(
    data_dir: Path,
    line: OfficialLine,
    *,
    key: GWKey,
    parent_run_id: str,
    checkpoint: str | None,
    squad: object,
    chips: PolicyChips,
    build_id: str,
    fp: str,
    prod_tag: str | None,
    kind: RunKind,
    purpose: str | None,
    squad_source: str | None = None,
) -> str:
    """Plan one slate line into a new plan run."""
    if not isinstance(squad, SquadState):
        raise TypeError(f"expected SquadState, got {type(squad).__name__}")
    with timed_phase("plan"):
        _plan, _path, _report, run_id = run_plan(
            data_dir,
            line.spec,
            key.season,
            key.gw,
            line.horizon,
            squad=squad,
            squad_source=squad_source,
            chip_arm=chips.arm,
            chip_hold_gate_path=(
                chip_hold_gate_config_path(chips.hold_gate)
                if chips.arm in HOLD_GATE_ARMS
                else None
            ),
            force_play=chips.force_play,
            wildcard_hold_path=(
                None
                if chips.arm not in TERMINAL_VALUE_ARMS
                or (name := chips.wildcard_hold_for(line.horizon)) is None
                else wildcard_hold_config_path(name)
            ),
            run_kind=kind,
            checkpoint=checkpoint,
            line=line.line,
            squad_mode=line.squad_mode,
            parent_run_id=parent_run_id,
            build_id=build_id,
            fp=fp,
            prod_tag=prod_tag,
            purpose=purpose,
        )
        return run_id


def _pmf_builder(
    model: object,
    view: PITView,
    *,
    as_of: GWKey,
    deadline_utc: datetime,
    horizon: int,
    n_sims: int,
):
    """Return ``run_id -> (points_pmf, points_pmf_gw)`` streaming per GW (#372).

    Callers must only pass a ``SampledPointsPredictor`` (non-sampled baselines
    skip PMF in ``slate_predict``, #391).
    """
    if not isinstance(model, SampledPointsPredictor):
        raise TypeError(
            "points_pmf builder requires SampledPointsPredictor.sample(); "
            f"got {type(model).__name__}"
        )
    sampled: SampledPointsPredictor = model

    def _build(run_id: str) -> tuple[pl.DataFrame, pl.DataFrame]:
        keys = horizon_for(as_of, horizon)
        players: pl.DataFrame = (
            view.latest("players", by=["season", "player_key"])
            .select("player_key", "team_key")
            .unique(subset=["player_key"], keep="last")
            .collect()
        )

        def _sample(chunk: Sequence[GWKey]) -> pl.DataFrame:
            return sampled.sample(view, list(chunk), n_sims)

        with timed_phase("points_pmf"):
            return points_pmf_tables_from_sample(
                _sample,
                horizon_keys=keys,
                players=players,
                run_id=run_id,
                as_of=as_of,
                deadline_utc=deadline_utc,
            )

    return _build

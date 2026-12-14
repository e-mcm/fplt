"""Cheap idempotent ops tick: curated hydrate, catch up, checkpoints, alarms.

GitHub Actions runs this on an offset cron ``7,22,37,52`` (see ``ops-tick.yml``).
Extra ticks are safe: ``catch_up``, deadline checkpoints, and the no-plan /
missing-official-slate alarms no-op when nothing is due. Missed checkpoint
minutes are caught up on the next tick (ops-02).

#346: ops never pulls ``raw/``. Each tick reads ``status/curated/latest.json``
and the build manifest, skips when ``runs/by_fp/`` already has the fingerprint,
and otherwise pulls only ``required_tables(spec)`` into ``staged/``.

#374: non-checkpoint fingerprint changes run a light ``kind=adhoc``
``purpose=fingerprint`` predict+plan for the primary line only (no PMF,
lab bucket, ``by_fp``). Quiet window
(``ops.background_quiet_minutes``) skips that work near a checkpoint.
Official T−90m / ``run_now`` keep the full slate via
``run_official_checkpoint`` (PMF, all lines, official pointers).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fplt.auth import AuthCheckResult, check_token, with_manual_apply_banner
from fplt.automation.bench import load_bench_config
from fplt.automation.checkpoints import (
    Checkpoint,
    MissingOfficialSlateAlarm,
    NoPlanAlarm,
    due_checkpoints,
    due_missing_official_slate_alarm,
    due_no_plan_alarms,
    in_background_quiet_window,
    next_upcoming_deadline,
    push_alarm_markers,
    push_checkpoint_markers,
    resolve_done_sets,
    write_alarm_marker,
    write_notified_marker,
    write_plan_checkpoint_marker,
)
from fplt.automation.cycle import (
    catch_up,
    pending_checked,
    plan_deadline,
    plans_exist,
    pre_deadline,
    reports,
)
from fplt.automation.history_guard import enforce_training_history
from fplt.automation.model_health import load_model_health_config
from fplt.automation.model_health_report import post_gw_model_health
from fplt.automation.notify import notify_recommendation
from fplt.automation.official_slate import (
    OfficialCheckpointResult,
    ensure_slate_runs,
    run_official_checkpoint,
)
from fplt.automation.ops_data import (
    LineFpDecision,
    StaleBuildError,
    decisions_for_slate,
    enforce_build_freshness,
    load_ops_build_context,
    pull_required_tables,
    safe_entry_state_digest,
    tables_for_slate,
    throttle_allows,
)
from fplt.automation.ops_feeds import FeedRefreshResult
from fplt.automation.ops_timing import finalize_ops_timing, record_job_setup
from fplt.automation.post_gw import (
    PostGwFailedError,
    has_pending_post_gw,
    run_pending_post_gw,
)
from fplt.automation.post_gw_lines import PostGwInputError
from fplt.automation.production import ProductionOps, load_production_ops
from fplt.automation.recommendation_digest import attach_recommendation_digest
from fplt.automation.release import resolve_prod_tag_label
from fplt.automation.runbook import (
    OPS_01_TOKEN_EXPIRY,
    OPS_02_NO_PLAN,
    OPS_02_OFFICIAL_SLATE_MISSING,
)
from fplt.automation.slate_gate import SlateInputError, check_slate
from fplt.automation.status import publish_ops_status, record_last_error
from fplt.data.fpl_client import FPLClient
from fplt.data.remote import Remote
from fplt.data.snapshots import RawSource
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.settings import Settings, get_settings
from fplt.store.fingerprint import required_tables
from fplt.store.official import official_checkpoint_dir
from fplt.types import GWKey
from fplt.utils.frames import require_not_none
from fplt.utils.logging import (
    capture_ops_log,
    log_context,
    write_ops_log_once,
)
from fplt.utils.timing import rss_warn_threshold, timed_phase, timing_session

logger = logging.getLogger(__name__)


def _empty_ids() -> list[str]:
    """Empty mutable list for dataclass defaults."""
    return []


def _empty_gw_keys() -> list[GWKey]:
    """Empty GWKey list for dataclass defaults."""
    return []


def manual_checkpoint_id(now: datetime) -> str:
    """Return a write-once ``manual-<UTC stamp>`` checkpoint id (second grain).

    Args:
        now: Clock used for the stamp (converted to UTC).

    Returns:
        Id such as ``manual-20261128T073015Z``.
    """
    moment = now if now.tzinfo is not None else now.replace(tzinfo=UTC)
    return f"manual-{moment.astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')}"


@dataclass(frozen=True)
class OpsTickResult:
    """Counts and gameweeks from one ``run_ops_tick`` call.

    Attributes:
        snapshots_fetched: New raw files copied by ``fetch_raw``.
        staged_snapshots: Bootstrap captures ingested by ``ingest_raw``.
        understat_matches: Understat match files staged.
        api_football_captures: API-Football injury captures staged.
        catch_up_planned: Checked gameweeks planned by ``catch_up`` this run.
        pre_deadline_planned: Deadline planned by the 3h ``pre_deadline`` path.
        checkpoints_run: Checkpoint ids completed this tick.
        no_plan_alarms: Alarm ids fired this tick (``retry`` / ``urgent`` /
            ``missing_official_slate``).
        still_pending: Checked gameweeks still missing a plan after the run.
        models: Spec names used for planning.
        horizon: Plan horizon used.
        upcoming: Upcoming deadline key when checkpoints were evaluated.
        auth_level: ops-01 token check level (``ok`` / ``soft_skip`` / …).
        auth_manual_apply: True when plan notifications carry the manual-apply
            banner because the token is already dead.
        post_gw_runs: Checked gameweeks that received a new ``purpose=post_gw``
            analysis run this tick (#393).
    """

    snapshots_fetched: int
    staged_snapshots: int
    understat_matches: int
    api_football_captures: int
    catch_up_planned: list[GWKey]
    pre_deadline_planned: GWKey | None
    still_pending: list[GWKey]
    models: list[str]
    horizon: int
    checkpoints_run: list[str] = field(default_factory=_empty_ids)
    no_plan_alarms: list[str] = field(default_factory=_empty_ids)
    upcoming: GWKey | None = None
    auth_level: str = "ok"
    auth_manual_apply: bool = False
    post_gw_runs: list[GWKey] = field(default_factory=_empty_gw_keys)


def run_ops_tick(
    data_dir: Path | None = None,
    *,
    now: datetime | None = None,
    models: list[str] | None = None,
    horizon: int | None = None,
    source: RawSource = "auto",
    settings: Settings | None = None,
    notify: bool = True,
    run_now: bool = False,
) -> OpsTickResult:
    """Hydrate from curated build, catch up, run due checkpoints, raise alarms.

    Never pulls ``raw/`` (#346). ``source`` remains for CLI compatibility but is
    ignored for data ingest.

    Args:
        data_dir: Root with ``curated/``, ``staged/``, and ``plans/``. Defaults
            to ``Settings.data_dir``.
        now: Clock for checkpoints and the pre-deadline window. Defaults to
            ``datetime.now(UTC)``.
        models: YAML spec names. Defaults to ``load_production_ops().models``.
        horizon: Weeks each plan looks ahead. Defaults to
            ``load_production_ops().plan_horizon``.
        source: Ignored (#346; curated path only). Kept for CLI compatibility.
        settings: Optional settings for notify and bucket credentials.
        notify: When True, push recommendation / alarm messages via ntfy/SMTP.
        run_now: When True, hydrate the curated build then run the official
            slate under a new ``manual-<UTC stamp>`` checkpoint for the
            upcoming GW (#364). Reuses ``by_fp`` runs when fingerprints match
            and still writes a fresh manual pointer. Does not mark T−*
            checkpoints done, write ``applied.json``, or send recommendation
            ntfy.

    Returns:
        Counts and planned / pending gameweeks for the operator status print.

    Raises:
        RemoteError: An rclone pull against the curated / by_fp prefix failed.
        StaleBuildError: A refresh checkpoint refused an aged curated build.
        ValueError: ``run_now`` requested with no upcoming deadline.
        PostGwFailedError: A post_gw input failed (F7); raised after the rest
            of the tick (checkpoints included) has run.
        SlateInputError: The T−90m slate gate failed (F6); raised after the
            rest of the tick has run.
    """
    del source  # curated path only (#346); no raw/
    cfg = get_settings() if settings is None else settings
    root = cfg.data_dir if data_dir is None else data_dir
    ops = load_production_ops()
    chosen = list(ops.models) if models is None else models
    steps = ops.plan_horizon if horizon is None else horizon
    moment = datetime.now(UTC) if now is None else now
    prod_tag = resolve_prod_tag_label()
    # Manual previews never push recommendation / alarm ntfy (#364).
    notify_live = False if run_now else notify
    # Feed counts stay zero: ops no longer pulls/stages raw snapshots.
    feeds = FeedRefreshResult(0, 0, 0, 0)

    with (
        timing_session() as timings,
        rss_warn_threshold(load_bench_config().rss_warn_kb()),
    ):
        record_job_setup(timings)
        try:
            ctx = load_ops_build_context(root, settings=cfg)
            if ctx is None:
                logger.warning("ops_tick: no curated latest; idle (never pulls raw/)")
                return _idle_result(
                    root,
                    moment,
                    chosen,
                    steps,
                    feeds,
                    settings=cfg,
                    timings=timings,
                )

            # Cheap bootstrap: gameweeks alone for deadline discovery.
            pull_required_tables(root, ctx.build.build_id, {"gameweeks"}, settings=cfg)
            store = DataStore(root)
            checkpoint_ids: list[str] = []
            alarm_ids: list[str] = []
            post_gw_keys: list[GWKey] = []
            post_gw_failures: list[PostGwInputError] = []
            slate_errors: list[SlateInputError] = []
            upcoming_key: GWKey | None = None
            notified_plan = False
            upcoming_deadline: datetime | None = None
            official_cp_dir: Path | None = None

            upcoming = next_upcoming_deadline(store, moment)
            if upcoming is not None:
                upcoming_key, upcoming_deadline = upcoming

            # ops-01: watch token expiry before planning; never abort the tick.
            auth = check_token(
                now=moment,
                next_deadline=upcoming_deadline,
                deadline_aware=True,
                allow_missing=True,
            )
            _notify_auth_check(cfg, auth, notify=notify_live)

            # #380: the squad is part of plan identity (a transfer re-plans).
            squad_digest = (
                safe_entry_state_digest(cfg) if upcoming_key is not None else None
            )
            primary = ops.primary_line()
            primary_line = primary.line
            # #374: mid-week idle / fingerprint use adhoc primary-only fps;
            # checkpoints / run_now use official full-slate fps (kind in hash).
            fingerprint_decisions = (
                decisions_for_slate(
                    ops,
                    ctx.build,
                    upcoming_key,
                    data_dir=root,
                    prod_tag=prod_tag,
                    remote_by_fp=ctx.remote_by_fp,
                    squad_digest=squad_digest,
                    kind="adhoc",
                    lines=(primary,),
                )
                if upcoming_key is not None
                else []
            )
            slate_decisions = (
                decisions_for_slate(
                    ops,
                    ctx.build,
                    upcoming_key,
                    data_dir=root,
                    prod_tag=prod_tag,
                    remote_by_fp=ctx.remote_by_fp,
                    squad_digest=squad_digest,
                    kind="official",
                )
                if upcoming_key is not None
                else []
            )
            all_fps_done = bool(fingerprint_decisions) and all(
                item.skip for item in fingerprint_decisions
            )

            # Resolve checkpoint / alarm due-ness before pulling full tables.
            due: list[Checkpoint] = []
            slate_lines = tuple(line.line for line in ops.decision_lines())
            done: frozenset[str] = frozenset()
            alarms_done: frozenset[str] = frozenset()
            quiet = False
            if upcoming is not None:
                upcoming_key = require_not_none(upcoming_key, what="upcoming_key")
                upcoming_deadline = require_not_none(
                    upcoming_deadline, what="upcoming_deadline"
                )
                done, alarms_done = resolve_done_sets(
                    root,
                    upcoming_key,
                    primary_line=primary_line,
                    slate_lines=slate_lines,
                    settings=cfg,
                )
                due = list(due_checkpoints(moment, upcoming_deadline, done))
                quiet = in_background_quiet_window(
                    moment,
                    upcoming_deadline,
                    done,
                    timedelta(minutes=ops.background_quiet_minutes),
                )

            # #393: a checked GW without a post_gw by_fp entry is work due.
            post_gw_due = has_pending_post_gw(
                root,
                store,
                ctx.build,
                ops=ops,
                prod_tag=prod_tag,
                remote_by_fp=ctx.remote_by_fp,
            )

            # run_now always continues: reuse by_fp runs but write a new
            # manual-* pointer even when fingerprints are unchanged (#364).
            if all_fps_done and not due and not run_now and not post_gw_due:
                logger.info(
                    "ops_tick: idle — fingerprints unchanged, no checkpoint due"
                )
                publish_ops_status(
                    root,
                    now=moment,
                    models=list(chosen),
                    horizon=steps,
                    settings=cfg,
                    clear_error=True,
                )
                finalize_ops_timing(
                    "ops_tick",
                    timings,
                    root,
                    meta={"models": list(chosen), "horizon": steps, "idle": True},
                    succeeded=True,
                )
                return OpsTickResult(
                    snapshots_fetched=0,
                    staged_snapshots=0,
                    understat_matches=0,
                    api_football_captures=0,
                    catch_up_planned=[],
                    pre_deadline_planned=None,
                    still_pending=[],
                    models=list(chosen),
                    horizon=steps,
                    upcoming=upcoming_key,
                    auth_level=auth.level,
                    auth_manual_apply=auth.manual_apply,
                )

            # Work is due: hydrate required tables (never raw/).
            pull_required_tables(
                root,
                ctx.build.build_id,
                tables_for_slate(ops),
                settings=cfg,
            )
            store = DataStore(root)

            # #285: abort before catch-up / official pointers when history is thin.
            enforce_training_history(
                store,
                now=moment,
                min_prior_seasons=ops.min_prior_seasons,
                settings=cfg,
                notify=notify_live,
                source="ops-tick",
            )

            if run_now:
                official = _run_manual_preview(
                    root,
                    moment,
                    ops=ops,
                    upcoming=upcoming,
                    settings=cfg,
                    auth=auth,
                    build_id=ctx.build.build_id,
                    prod_tag=prod_tag,
                    decisions=slate_decisions,
                )
                checkpoint_ids.append(official.checkpoint)
                official_cp_dir = official.checkpoint_dir
                upcoming_key = GWKey(official.season, official.gw)
                caught: list[GWKey] = []
                due_gw: GWKey | None = None
            else:
                logger.info("ops_tick: catch_up models=%s horizon=%s", chosen, steps)
                caught = catch_up(root, chosen, horizon=steps)

                # #393: write-once post_gw analysis when data_checked flips.
                try:
                    with timed_phase("post_gw"), FPLClient(api_token=None) as fpl:
                        post_results = run_pending_post_gw(
                            root,
                            store,
                            ctx.build,
                            ops=ops,
                            prod_tag=prod_tag,
                            settings=cfg,
                            notify=notify_live,
                            remote_by_fp=ctx.remote_by_fp,
                            remote=Remote.from_settings(cfg),
                            fpl=fpl,
                        )
                    post_gw_keys = [
                        item.key for item in post_results if item.run_id is not None
                    ]
                    # F7: raised at the end of the tick, after the checkpoints.
                    post_gw_failures = [
                        exc for item in post_results for exc in item.failures
                    ]
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    logger.exception("ops_tick: post_gw failed (non-fatal): %s", exc)

                # B7: challenger predicts + model-health board, once per new
                # checked GW (post_gw is write-once). Alert only; non-fatal.
                if post_gw_keys:
                    try:
                        with timed_phase("model_health"):
                            _post_gw_model_health(
                                root,
                                post_gw_keys,
                                build_id=ctx.build.build_id,
                                settings=cfg,
                                notify=notify_live,
                            )
                    except Exception as exc:
                        logger.exception(
                            "ops_tick: model health failed (non-fatal): %s", exc
                        )

                # Mid-week light fingerprint (#374): adhoc primary-only,
                # no PMF / official pointers. Skip inside the quiet window
                # before a checkpoint so background work never collides.
                if (
                    upcoming_key is not None
                    and fingerprint_decisions
                    and not due
                    and not quiet
                    and not all(item.skip for item in fingerprint_decisions)
                    and any(
                        throttle_allows(
                            root,
                            item.line,
                            now=moment,
                            min_interval=timedelta(
                                minutes=ops.min_run_interval_minutes
                            ),
                            checkpoint=False,
                        )
                        for item in fingerprint_decisions
                        if not item.skip
                    )
                ):
                    logger.info(
                        "ops_tick: fingerprint run for %s (adhoc primary, no PMF)",
                        upcoming_key,
                    )
                    with timed_phase("fingerprint"):
                        ensure_slate_runs(
                            root,
                            ops,
                            upcoming_key,
                            settings=cfg,
                            build_id=ctx.build.build_id,
                            prod_tag=prod_tag,
                            decisions=fingerprint_decisions,
                            checkpoint=None,
                            now=moment,
                            slate="fingerprint",
                        )
                elif (
                    quiet
                    and fingerprint_decisions
                    and not all(item.skip for item in fingerprint_decisions)
                ):
                    logger.info(
                        "ops_tick: skipping fingerprint run — quiet window "
                        "(%s min before next checkpoint)",
                        ops.background_quiet_minutes,
                    )

                if upcoming is not None:
                    upcoming_key = require_not_none(upcoming_key, what="upcoming_key")
                    upcoming_deadline = require_not_none(
                        upcoming_deadline, what="upcoming_deadline"
                    )
                    deadline = upcoming_deadline
                    logger.info(
                        "ops_tick: checkpoints key=%s due=%s",
                        upcoming_key,
                        [cp.id for cp in due],
                    )
                    for checkpoint in due:
                        if checkpoint.id in ("T-90m", "T-30m"):
                            try:
                                enforce_build_freshness(
                                    ctx.pointer,
                                    now=moment,
                                    ops=ops,
                                    settings=cfg,
                                    notify=notify_live,
                                    checkpoint=checkpoint.id,
                                )
                            except StaleBuildError:
                                logger.exception(
                                    "ops_tick: skipping %s — curated build stale",
                                    checkpoint.id,
                                )
                                continue
                        try:
                            _, sent, official = _run_checkpoint(
                                root,
                                upcoming_key,
                                checkpoint,
                                moment,
                                chosen,
                                steps,
                                cfg,
                                ops=ops,
                                notify=notify_live,
                                auth=auth,
                                build_id=ctx.build.build_id,
                                prod_tag=prod_tag,
                                decisions=slate_decisions,
                            )
                        except SlateInputError as exc:
                            # F6: fail the job after the rest of the tick.
                            logger.warning(
                                "ops_tick: %s slate failed; raising at tick end",
                                checkpoint.id,
                            )
                            slate_errors.append(exc)
                            continue
                        _record_checkpoint_done(
                            root,
                            upcoming_key,
                            checkpoint,
                            primary_line=primary_line,
                            notified=sent,
                            notify_enabled=notify_live,
                            settings=cfg,
                        )
                        checkpoint_ids.append(checkpoint.id)
                        if sent:
                            notified_plan = True
                        if official is not None:
                            official_cp_dir = official.checkpoint_dir
                        # Apply is ops-05; never call apply here even when
                        # checkpoint.apply.
                        if checkpoint.apply:
                            logger.info(
                                "ops_tick: skipping apply at %s (ops-05 not landed)",
                                checkpoint.id,
                            )

                    has_plan = plans_exist(root, chosen, upcoming_key, steps)
                    # Refresh alarm done set after checkpoints may have written
                    # markers.
                    _, alarms_done = resolve_done_sets(
                        root,
                        upcoming_key,
                        primary_line=primary_line,
                        slate_lines=slate_lines,
                        settings=cfg,
                    )
                    alarms = due_no_plan_alarms(
                        moment,
                        deadline,
                        has_plan=has_plan,
                        alarms_done=alarms_done,
                    )
                    for alarm in alarms:
                        # A successful T−3h retry can create the plan; skip
                        # later alarms.
                        if plans_exist(root, chosen, upcoming_key, steps):
                            break
                        _run_no_plan_alarm(
                            root,
                            upcoming_key,
                            alarm,
                            moment,
                            chosen,
                            steps,
                            cfg,
                            notify=notify_live,
                            ready=_primary_ready(root, ops),
                        )
                        write_alarm_marker(root, upcoming_key, alarm.id)
                        push_alarm_markers(root, upcoming_key, settings=cfg)
                        alarm_ids.append(alarm.id)

                    # Refresh done sets after no-plan markers / T−90m writes.
                    done_after, alarms_done = resolve_done_sets(
                        root,
                        upcoming_key,
                        primary_line=primary_line,
                        slate_lines=slate_lines,
                        settings=cfg,
                    )
                    slate_alarm = due_missing_official_slate_alarm(
                        moment,
                        deadline,
                        has_official_slate="T-90m" in done_after,
                        alarms_done=alarms_done,
                    )
                    if slate_alarm is not None:
                        _run_missing_official_slate_alarm(
                            upcoming_key,
                            slate_alarm,
                            settings=cfg,
                            notify=notify_live,
                        )
                        write_alarm_marker(root, upcoming_key, slate_alarm.id)
                        push_alarm_markers(root, upcoming_key, settings=cfg)
                        alarm_ids.append(slate_alarm.id)

                logger.info("ops_tick: pre_deadline now=%s", moment.isoformat())
                due_gw = pre_deadline(
                    root, moment, chosen, horizon=steps, ready=_primary_ready(root, ops)
                )

                if notify_live and (caught or due_gw is not None) and not notified_plan:
                    report = reports(root) or "No plan yet."
                    text = (
                        compose_recommendation(
                            root,
                            upcoming_key,
                            report,
                            auth,
                            spec_label=primary.spec,
                        )
                        if upcoming_key is not None
                        else with_manual_apply_banner(report, auth)
                    )
                    notify_recommendation(cfg, "fplt recommendation", text)

                # ops-09: alert-only live drift vs backtest (never auto-switch).
                if caught:
                    try:
                        from fplt.automation.drift import run_live_drift_monitor

                        drift_reports = run_live_drift_monitor(
                            root,
                            model_names=chosen,
                            settings=cfg,
                            notify=notify_live,
                        )
                        for drift in drift_reports:
                            if drift.alerted:
                                logger.warning(
                                    "ops_tick drift alert model_id=%s metrics=%s",
                                    drift.model_id,
                                    [alert.metric for alert in drift.alerts],
                                )
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        logger.exception(
                            "ops_tick: drift monitor failed (non-fatal): %s", exc
                        )

            waiting = pending_checked(store, root, chosen, steps)
            result = OpsTickResult(
                snapshots_fetched=feeds.snapshots_fetched,
                staged_snapshots=feeds.staged_snapshots,
                understat_matches=feeds.understat_matches,
                api_football_captures=feeds.api_football_captures,
                catch_up_planned=caught,
                pre_deadline_planned=due_gw,
                still_pending=waiting,
                models=list(chosen),
                horizon=steps,
                checkpoints_run=checkpoint_ids,
                no_plan_alarms=alarm_ids,
                upcoming=upcoming_key,
                auth_level=auth.level,
                auth_manual_apply=auth.manual_apply,
                post_gw_runs=post_gw_keys,
            )
            due_key = result.pre_deadline_planned
            logger.info(
                "ops_tick done fetched=%s staged=%s catch_up=%s checkpoints=%s "
                "alarms=%s pre_deadline=%s pending=%s",
                result.snapshots_fetched,
                result.staged_snapshots,
                [str(key) for key in result.catch_up_planned],
                result.checkpoints_run,
                result.no_plan_alarms,
                None if due_key is None else str(due_key),
                [str(key) for key in result.still_pending],
            )
            if slate_errors:
                raise slate_errors[0]
            if post_gw_failures:
                raise PostGwFailedError(post_gw_failures)
            publish_ops_status(
                root,
                now=moment,
                models=list(chosen),
                horizon=steps,
                settings=cfg,
                clear_error=True,
            )
            finalize_ops_timing(
                "ops_tick",
                timings,
                root,
                meta={"models": list(chosen), "horizon": steps},
                checkpoint_dir=official_cp_dir,
                succeeded=True,
            )
            return result
        except Exception as exc:
            try:
                finalize_ops_timing(
                    "ops_tick",
                    timings,
                    root,
                    meta={"models": list(chosen), "horizon": steps},
                    succeeded=False,
                )
            except Exception:
                logger.exception("failed to write partial ops-tick timing")
            try:
                record_last_error(root, exc, source="ops-tick", now=moment)
                publish_ops_status(
                    root,
                    now=moment,
                    models=list(chosen),
                    horizon=steps,
                    settings=cfg,
                    clear_error=False,
                )
            except Exception:
                logger.exception("failed to publish status after ops-tick error")
            raise


def compose_recommendation(
    data_dir: Path,
    key: GWKey,
    report: str,
    auth: AuthCheckResult | None,
    *,
    spec_label: str,
) -> str:
    """Build the recommendation alert: this-GW leaders, then the plan report.

    The manual-apply banner stays above both when the token is already dead.
    A digest that cannot be built is omitted and the report still sends.

    Args:
        data_dir: Local data root.
        key: Deadline the alert is about.
        report: Newest plan ``report.md``, or the no-plan line.
        auth: Token check from this tick. ``None`` skips the banner.
        spec_label: Primary official spec whose predict run is ranked.

    Returns:
        Alert body ending with a newline when it is non-empty.
    """
    body = attach_recommendation_digest(data_dir, key, report, spec_label=spec_label)
    if auth is None:
        return body if body.endswith("\n") else f"{body}\n"
    return with_manual_apply_banner(body, auth)


def _primary_ready(root: Path, ops: ProductionOps) -> Callable[[GWKey], bool]:
    """Gate the primary before an unscheduled plan (F6, ``background``).

    The pre-deadline refresh and the T−3h no-plan retry plan the primary
    outside a checkpoint: a gap logs a WARNING and skips that plan, and the
    next tick tries again (implementation choice, step 30).
    """

    def ready(key: GWKey) -> bool:
        gate = check_slate(
            root,
            ops,
            key,
            mode="background",
            checkpoint="pre_deadline",
            lines=(ops.primary_line(),),
        )
        return bool(gate.runnable())

    return ready


def _post_gw_model_health(
    root: Path,
    keys: list[GWKey],
    *,
    build_id: str,
    settings: Settings,
    notify: bool,
) -> None:
    """Pull challenger tables, then run ``post_gw_model_health`` (B7)."""
    config = load_model_health_config()
    specs = load_model_specs()
    tables: set[str] = set()
    for name in config.post_gw_predict:
        tables |= required_tables(specs[name])
    if tables:
        pull_required_tables(root, build_id, tables, settings=settings)
    post_gw_model_health(root, keys, settings=settings, notify=notify, config=config)


def _run_manual_preview(
    root: Path,
    moment: datetime,
    *,
    ops: ProductionOps,
    upcoming: tuple[GWKey, datetime] | None,
    settings: Settings,
    auth: AuthCheckResult,
    build_id: str,
    prod_tag: str | None,
    decisions: list[LineFpDecision],
) -> OfficialCheckpointResult:
    """Run the official slate under a new ``manual-<stamp>`` checkpoint (#364).

    Passes ``decisions`` so unchanged fingerprints reuse existing runs
    (#346) while still writing a fresh manual pointer. Does not mark T−*
    checkpoints, write ``applied.json``, or send ntfy.
    """
    if upcoming is None:
        raise ValueError(
            "run_now requires an upcoming deadline in staged gameweeks; none found"
        )
    key, _deadline = upcoming
    checkpoint = manual_checkpoint_id(moment)
    logger.info(
        "ops_tick: run_now official slate checkpoint=%s key=%s "
        "build_id=%s skip_lines=%s",
        checkpoint,
        key,
        build_id,
        sum(1 for item in decisions if item.skip),
    )
    with (
        log_context(
            checkpoint=checkpoint,
            season=key.season,
            gw=key.gw,
        ),
        capture_ops_log() as ops_log,
    ):
        official = run_official_checkpoint(
            root,
            ops,
            key,
            settings=settings,
            build_id=build_id,
            prod_tag=prod_tag,
            decisions=decisions,
            now=moment,
            checkpoint=checkpoint,
            apply_primary=False,
        )
        try:
            write_ops_log_once(official.checkpoint_dir, ops_log.lines)
        except FileExistsError:
            logger.info(
                "ops_tick: ops_log already present at %s (write-once)",
                official.checkpoint_dir,
            )
    logger.info(
        "ops_tick: run_now done checkpoint=%s auth=%s (no T-* / applied / ntfy)",
        official.checkpoint,
        auth.level,
    )
    return official


def _notify_auth_check(
    settings: Settings,
    auth: AuthCheckResult,
    *,
    notify: bool,
) -> None:
    """Push an ops-01 alert when the token is warning/urgent; soft-skip is quiet."""
    logger.info(
        "ops_tick: auth check level=%s reason=%s manual_apply=%s",
        auth.level,
        auth.reason,
        auth.manual_apply,
    )
    if auth.level == "soft_skip":
        logger.info("ops_tick: %s", auth.message)
        return
    if not notify or auth.level not in ("warning", "urgent"):
        return
    priority = "5" if auth.level == "urgent" else None
    notify_recommendation(
        settings,
        f"fplt auth {auth.level}",
        auth.message,
        priority=priority,
        runbook_anchor=OPS_01_TOKEN_EXPIRY,
    )


def _record_checkpoint_done(
    root: Path,
    key: GWKey,
    checkpoint: Checkpoint,
    *,
    primary_line: str,
    notified: bool,
    notify_enabled: bool,
    settings: Settings,
) -> None:
    """Write write-once official markers for a completed checkpoint and push.

    T−90m pointers are written by ``run_official_checkpoint``. Plan checkpoints
    write ``line=<primary>.json``; T−6h also writes ``notified.json`` when the
    ntfy send succeeded, or when notify is disabled for the tick. A failed
    send leaves ``notified.json`` absent so the next tick retries.
    """
    if checkpoint.id == "T-90m":
        # Official slate finalize + push already recorded every line pointer.
        return
    write_plan_checkpoint_marker(
        root,
        key,
        checkpoint.id,
        primary_line=primary_line,
    )
    if checkpoint.id == "T-6h":
        if notify_enabled and not notified:
            logger.info(
                "ops_tick: T-6h plan marker written without notified.json "
                "(notify failed); will retry notify next tick"
            )
            push_checkpoint_markers(root, key, checkpoint.id, settings=settings)
            return
        write_notified_marker(root, key)
    push_checkpoint_markers(root, key, checkpoint.id, settings=settings)


def _idle_result(
    root: Path,
    moment: datetime,
    models: list[str],
    horizon: int,
    feeds: FeedRefreshResult,
    *,
    settings: Settings,
    timings: object,
) -> OpsTickResult:
    """Publish status/timing for a tick with no curated build."""
    del feeds
    publish_ops_status(
        root,
        now=moment,
        models=list(models),
        horizon=horizon,
        settings=settings,
        clear_error=True,
    )
    finalize_ops_timing(
        "ops_tick",
        timings,  # type: ignore[arg-type]
        root,
        meta={"models": list(models), "horizon": horizon, "idle": True},
        succeeded=True,
    )
    return OpsTickResult(
        snapshots_fetched=0,
        staged_snapshots=0,
        understat_matches=0,
        api_football_captures=0,
        catch_up_planned=[],
        pre_deadline_planned=None,
        still_pending=[],
        models=list(models),
        horizon=horizon,
    )


def _run_checkpoint(
    root: Path,
    key: GWKey,
    checkpoint: Checkpoint,
    now: datetime,
    models: list[str],
    horizon: int,
    settings: Settings,
    *,
    ops: ProductionOps,
    notify: bool,
    auth: AuthCheckResult | None = None,
    build_id: str | None = None,
    prod_tag: str | None = None,
    decisions: list[LineFpDecision] | None = None,
) -> tuple[bool, bool, OfficialCheckpointResult | None]:
    """Execute one due checkpoint.

    Returns:
        ``(planned, notified, official)`` where ``official`` is set only for
        the T−90m official slate.
    """
    with (
        log_context(
            checkpoint=checkpoint.id,
            season=key.season,
            gw=key.gw,
        ),
        capture_ops_log() as ops_log,
    ):
        planned = False
        official: OfficialCheckpointResult | None = None
        if checkpoint.id == "T-90m":
            logger.info("ops_tick: official slate at %s for %s", checkpoint.id, key)
            official = run_official_checkpoint(
                root,
                ops,
                key,
                settings=settings,
                build_id=build_id,
                prod_tag=prod_tag,
                decisions=decisions,
                now=now,
                notify=notify,
            )
            planned = True
        elif checkpoint.plan or checkpoint.refresh:
            # F6b: alert-only gate; a failing primary is not planned here.
            gate = check_slate(
                root,
                ops,
                key,
                mode="readiness",
                checkpoint=checkpoint.id,
                settings=settings,
                notify=notify,
            )
            planned = bool(gate.runnable()) and plan_deadline(
                root,
                key,
                now,
                models,
                horizon,
                refresh_if_stale=checkpoint.refresh,
            )
        notified = False
        if notify and checkpoint.notify:
            report = reports(root) or f"No plan yet for {key.season} gw{key.gw}."
            text = compose_recommendation(
                root,
                key,
                report,
                auth,
                spec_label=ops.primary_line().spec,
            )
            notified = bool(
                notify_recommendation(
                    settings,
                    f"fplt plan {checkpoint.id} {key.season} gw{key.gw}",
                    text,
                )
            )
        logger.info(
            "ops_tick: checkpoint %s key=%s planned=%s notified=%s",
            checkpoint.id,
            key,
            planned,
            notified,
        )
        checkpoint_dir = (
            official.checkpoint_dir
            if official is not None
            else official_checkpoint_dir(
                root,
                season=key.season,
                gw=key.gw,
                checkpoint=checkpoint.id,
            )
        )
        try:
            write_ops_log_once(checkpoint_dir, ops_log.lines)
        except FileExistsError:
            logger.info(
                "ops_tick: ops_log already present at %s (write-once)",
                checkpoint_dir,
            )
    return planned, notified, official


def _run_no_plan_alarm(
    root: Path,
    key: GWKey,
    alarm: NoPlanAlarm,
    now: datetime,
    models: list[str],
    horizon: int,
    settings: Settings,
    *,
    notify: bool,
    ready: Callable[[GWKey], bool] | None = None,
) -> None:
    """Retry planning at T−3h; urgent-notify at T−2h if still missing."""
    if alarm.id == "retry":
        logger.warning(
            "ops_tick: no-plan retry at T−3h for %s; forcing plan_deadline",
            key,
        )
        plan_deadline(
            root,
            key,
            now,
            models,
            horizon,
            refresh_if_stale=True,
            ready=ready,
        )
        return
    # urgent
    message = (
        f"URGENT: no production plan for {key.season} gw{key.gw} at T−2h. "
        "Run `gh workflow run ops-tick.yml -f force_live=true` or "
        "`fplt ops-catchup` / `make ops-catchup`."
    )
    logger.error("ops_tick: %s", message)
    if notify:
        notify_recommendation(
            settings,
            f"fplt NO PLAN {key.season} gw{key.gw}",
            message,
            priority="5",
            runbook_anchor=OPS_02_NO_PLAN,
        )


def _run_missing_official_slate_alarm(
    key: GWKey,
    alarm: MissingOfficialSlateAlarm,
    *,
    settings: Settings,
    notify: bool,
) -> None:
    """Urgent-notify at T−60m when the T−90m official slate is still missing."""
    message = (
        f"URGENT: official slate missing for {key.season} gw{key.gw} at T−60m "
        f"(alarm={alarm.id}, no T−90m line pointers). "
        "Run `gh workflow run ops-tick.yml -f force_live=true` or "
        "`fplt ops-catchup` / `make ops-catchup`."
    )
    logger.error("ops_tick: %s", message)
    if notify:
        notify_recommendation(
            settings,
            f"fplt OFFICIAL SLATE MISSING {key.season} gw{key.gw}",
            message,
            priority="5",
            runbook_anchor=OPS_02_OFFICIAL_SLATE_MISSING,
        )


def format_ops_tick_status(result: OpsTickResult) -> str:
    """Render a human-readable status block for ``run_ops_tick``.

    Args:
        result: Outcome from ``run_ops_tick``.

    Returns:
        Multi-line text ending with a newline.
    """
    caught = (
        ", ".join(f"{key.season} gw{key.gw}" for key in result.catch_up_planned)
        or "none"
    )
    due = (
        "none"
        if result.pre_deadline_planned is None
        else (
            f"{result.pre_deadline_planned.season} gw{result.pre_deadline_planned.gw}"
        )
    )
    pending = (
        ", ".join(f"{key.season} gw{key.gw}" for key in result.still_pending) or "none"
    )
    post_gw = (
        ", ".join(f"{key.season} gw{key.gw}" for key in result.post_gw_runs) or "none"
    )
    models = ", ".join(result.models)
    checkpoints = ", ".join(result.checkpoints_run) or "none"
    alarms = ", ".join(result.no_plan_alarms) or "none"
    upcoming = (
        "none"
        if result.upcoming is None
        else f"{result.upcoming.season} gw{result.upcoming.gw}"
    )
    lines = [
        "ops-tick status",
        f"  snapshots fetched: {result.snapshots_fetched}",
        f"  staged snapshots:  {result.staged_snapshots}",
        f"  understat matches: {result.understat_matches}",
        f"  api_football:      {result.api_football_captures}",
        f"  models / horizon:  {models} / H={result.horizon}",
        f"  auth check:        {result.auth_level}"
        + (" (manual apply)" if result.auth_manual_apply else ""),
        f"  catch_up planned:  {caught}",
        f"  post_gw runs:      {post_gw}",
        f"  upcoming deadline: {upcoming}",
        f"  checkpoints run:   {checkpoints}",
        f"  alarms:            {alarms}",
        f"  pre_deadline:      {due}",
        f"  still pending:     {pending}",
    ]
    return "\n".join(lines) + "\n"

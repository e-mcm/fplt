"""Calibrate FPL chance flags from snapshot ``player_status`` (P1 / P2).

FPL publishes discrete chance-of-playing flags (0 / 25 / 50 / 75 / 100).
Using them at face value (``pct / 100``) mis-calibrates P(played) (P1), and
the availability gate historically left logistic P(≥60|start) ungated (P2).

When PIT-visible ``source=fpl_api`` status rows exist, fit empirical maps:

* ``play_gate[bucket]`` — replaces face-value as the availability multiplier
* ``long_factor[bucket]`` — multiplies P(≥60|start) relative to fully-available
  starters

Sparse buckets shrink toward face-value / 1.0. Vaastav-only windows keep the
identity maps so behaviour matches the pre-calibration gate.

``play_gate_mode`` picks what the play gate measures. ``absolute`` (default,
released behaviour) is the raw P(played | bucket) over every player, which
includes squad and rotation players who would not play when fit either; a
caller that multiplies the gate into a P(played) already built from each
player's selection history (the minutes heads) counts non-selection twice.
``relative`` divides by the play rate of unflagged players (null chance,
status not doubtful / unavailable), the population whose gate is 1.0, so a
bucket's gate is the availability penalty relative to no flag: bucket 100
sits near 1.0 and flagged buckets keep their relative discount.

``drop_stale`` treats ``chance_of_playing_this_round == 0`` with status ``a``
as a stale value FPL failed to clear and falls back to the next-round chance
(2026-27 GW11-13: 17 such deadline rows, 12 of them played).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import polars as pl

from fplt.data.pit import PITView
from fplt.models.components.minutes.common import UNAVAILABLE, PlayerAvailability

_SNAPSHOT = "fpl_api"
_BUCKETS = (0, 25, 50, 75, 100)
_DEFAULT_MIN_COUNT = 20
_FULL_BUCKET = 100
_AVAILABLE = "a"
_DOUBTFUL = "d"

PlayGateMode = Literal["absolute", "relative"]
"""How ``fit_chance_calibration`` scales the play gate (module docstring)."""


@dataclass(frozen=True)
class ChanceCalibration:
    """Empirical play-gate and ≥60|start factors keyed by chance bucket."""

    play_gate: dict[int, float]
    long_factor: dict[int, float]

    @staticmethod
    def identity() -> ChanceCalibration:
        """Face-value play gate and no ≥60|start adjustment."""
        return ChanceCalibration(play_gate={}, long_factor={})


def snap_chance_bucket(pct: float | None) -> int | None:
    """Snap an FPL chance percent to the nearest published flag bucket.

    Args:
        pct: Chance-of-playing in ``[0, 100]``, or null.

    Returns:
        One of ``0, 25, 50, 75, 100``, or ``None`` when ``pct`` is null.
    """
    if pct is None:
        return None
    value = float(pct)
    return min(_BUCKETS, key=lambda bucket: abs(bucket - value))


def effective_chance_pct(
    status: str | None,
    chance_next: float | None,
    *,
    chance_this: float | None = None,
) -> float | None:
    """Effective chance percent preferring this-round over next-round.

    Unavailable statuses without a numeric chance map to 0 so the calibrated
    gate can hard-zero them. Fully available null chance stays null (gate 1).
    """
    playing = chance_this if chance_this is not None else chance_next
    if playing is not None:
        return float(playing)
    if status in UNAVAILABLE:
        return 0.0
    return None


def is_stale_this_round(status: str | None, chance_this: float | None) -> bool:
    """Whether a this-round chance of 0 contradicts an available status.

    FPL sometimes leaves ``chance_of_playing_this_round`` at 0 after a player
    is cleared (status ``a``, next-round chance 100).

    Args:
        status: FPL status code.
        chance_this: This-round chance percent, or null.

    Returns:
        True only for status ``a`` with a this-round chance of exactly 0.
    """
    return status == _AVAILABLE and chance_this is not None and chance_this == 0.0


def drop_stale_this_round(row: PlayerAvailability) -> PlayerAvailability:
    """Return ``row`` with a stale this-round chance cleared.

    Args:
        row: Latest availability tags for one player.

    Returns:
        ``row`` unchanged, or a copy with ``chance_this=None`` (so the gate
        falls back to the next-round chance) when ``is_stale_this_round``.
    """
    if is_stale_this_round(row.status, row.chance_this):
        return replace(row, chance_this=None)
    return row


def calibrated_play_gate(
    pct: float | None,
    face_value: float,
    calibration: ChanceCalibration,
) -> float:
    """Replace face-value chance with the fitted play gate when mapped.

    Args:
        pct: Raw FPL chance percent (pre-snap).
        face_value: ``pct / 100`` (or status fallback) already in ``[0, 1]``.
        calibration: Fitted maps; missing buckets keep ``face_value``.

    Returns:
        Multiplier in ``[0, 1]``.
    """
    bucket = snap_chance_bucket(pct)
    if bucket is None:
        return float(face_value)
    mapped = calibration.play_gate.get(bucket)
    if mapped is None:
        return float(face_value)
    return float(mapped)


def calibrated_long_factor(
    pct: float | None,
    calibration: ChanceCalibration,
) -> float:
    """P(≥60|start) multiplier for a chance flag (P2).

    Fully available / unmapped buckets return 1.0 so healthy starts keep the
    logistic conditional. Flagged buckets scale toward the empirical ratio of
    P(≥60|start | flag) to P(≥60|start | 100%).
    """
    bucket = snap_chance_bucket(pct)
    if bucket is None or bucket >= _FULL_BUCKET:
        return 1.0
    return float(calibration.long_factor.get(bucket, 1.0))


def fit_chance_calibration(
    view: PITView,
    stats: pl.DataFrame,
    *,
    min_count: int = _DEFAULT_MIN_COUNT,
    play_gate_mode: PlayGateMode = "absolute",
    drop_stale: bool = False,
) -> ChanceCalibration:
    """Fit play-gate and ≥60|start maps from snapshot status at each deadline.

    Joins PIT ``player_status`` as-of each appearance's GW deadline, keeps
    ``source=fpl_api`` rows only, and estimates per-bucket rates. Buckets with
    fewer than ``min_count`` rows shrink toward face-value (play) or 1.0
    (long factor).

    Args:
        view: Deadline PIT view (status + gameweeks visible at ``as_of``).
        stats: ``player_fixture_stats`` rows with ``season``, ``gw``,
            ``player_key``, ``minutes``, ``starts``, and ideally ``source``.
        min_count: Pseudo-count target for shrinkage toward the prior.
        play_gate_mode: ``absolute`` (raw bucket play rate) or ``relative``
            (bucket play rate over the unflagged play rate, clipped to
            ``[0, 1]``). With no unflagged rows the bucket-100 rate is the
            reference; with neither, the play gate stays face-value.
        drop_stale: Bucket stale this-round zeros (``is_stale_this_round``)
            by their next-round chance instead.

    Returns:
        ``ChanceCalibration`` (identity when no snapshot rows are usable).

    Raises:
        ValueError: ``min_count`` below 1 or an unknown ``play_gate_mode``.
    """
    if min_count < 1:
        raise ValueError(f"min_count must be positive, got {min_count}")
    if play_gate_mode not in ("absolute", "relative"):
        raise ValueError(f"unknown play_gate_mode {play_gate_mode!r}")
    if stats.is_empty():
        return ChanceCalibration.identity()
    labelled = _status_at_deadline(view, stats)
    if labelled.is_empty():
        return ChanceCalibration.identity()
    if "source" in labelled.columns:
        labelled = labelled.filter(pl.col("source") == _SNAPSHOT)
    if labelled.is_empty():
        return ChanceCalibration.identity()
    return _calibration_from_labelled(
        labelled,
        min_count=min_count,
        play_gate_mode=play_gate_mode,
        drop_stale=drop_stale,
    )


def _calibration_from_labelled(
    labelled: pl.DataFrame,
    *,
    min_count: int,
    play_gate_mode: PlayGateMode,
    drop_stale: bool,
) -> ChanceCalibration:
    """Per-bucket maps from snapshot-labelled appearances (``fpl_api`` only)."""
    if "chance_of_playing_this_round" in labelled.columns:
        this_round = pl.col("chance_of_playing_this_round")
        if drop_stale:
            stale = ((pl.col("status") == _AVAILABLE) & (this_round == 0.0)).fill_null(
                False
            )
            this_round = pl.when(stale).then(None).otherwise(this_round)
        chance_expr = pl.coalesce(this_round, pl.col("chance_of_playing"))
    else:
        chance_expr = pl.col("chance_of_playing")
    # Unavailable with null chance → bucket 0; available null → drop (no flag).
    all_pct = labelled.with_columns(
        pl.when(chance_expr.is_not_null())
        .then(chance_expr)
        .when(pl.col("status").is_in(list(UNAVAILABLE)))
        .then(pl.lit(0.0))
        .otherwise(None)
        .alias("_chance_pct")
    )
    with_pct = all_pct.filter(pl.col("_chance_pct").is_not_null())
    if with_pct.is_empty():
        return ChanceCalibration.identity()
    bucketed = with_pct.with_columns(
        ((pl.col("_chance_pct") / 25.0).round() * 25.0)
        .clip(0.0, 100.0)
        .cast(pl.Int64)
        .alias("bucket"),
        (pl.col("minutes") > 0).cast(pl.Float64).alias("played"),
        (pl.col("starts") > 0).cast(pl.Float64).alias("started"),
        (pl.col("minutes") >= 60).cast(pl.Float64).alias("long"),
    )
    reference = (
        _reference_play_rate(all_pct, bucketed)
        if play_gate_mode == "relative"
        else None
    )
    play_gate: dict[int, float] = {}
    long_rate: dict[int, float] = {}
    for bucket in _BUCKETS:
        rows = bucketed.filter(pl.col("bucket") == bucket)
        n = rows.height
        if n == 0:
            continue
        emp_play = _series_mean(rows["played"])
        face = bucket / 100.0
        weight = min(1.0, n / float(min_count))
        if play_gate_mode == "absolute":
            play_gate[bucket] = weight * emp_play + (1.0 - weight) * face
        elif reference is not None:
            ratio = relative_play_rate(emp_play, reference)
            play_gate[bucket] = weight * ratio + (1.0 - weight) * face
        starters = rows.filter(pl.col("started") > 0.5)
        if starters.height > 0:
            long_rate[bucket] = _series_mean(starters["long"])
    baseline = long_rate.get(_FULL_BUCKET)
    if baseline is None or baseline <= 0.0:
        # Fall back to all fully-available starts if bucket 100 is empty.
        full = bucketed.filter(
            (pl.col("bucket") == _FULL_BUCKET) & (pl.col("started") > 0.5)
        )
        baseline = _series_mean(full["long"]) if full.height > 0 else None
    long_factor: dict[int, float] = {}
    if baseline is not None and baseline > 0.0:
        for bucket, rate in long_rate.items():
            if bucket >= _FULL_BUCKET:
                long_factor[bucket] = 1.0
                continue
            n_starts = bucketed.filter(
                (pl.col("bucket") == bucket) & (pl.col("started") > 0.5)
            ).height
            weight = min(1.0, n_starts / float(min_count))
            ratio = min(1.0, rate / baseline)
            long_factor[bucket] = weight * ratio + (1.0 - weight) * 1.0
    return ChanceCalibration(play_gate=play_gate, long_factor=long_factor)


def relative_play_rate(emp_play: float, reference: float) -> float:
    """Bucket play rate as a share of the unflagged rate, clipped to ``[0, 1]``.

    Args:
        emp_play: Empirical P(played) for one chance bucket.
        reference: Empirical P(played) of unflagged players.

    Returns:
        ``emp_play / reference`` clipped to ``[0, 1]``.

    Raises:
        ValueError: ``reference`` is not positive.
    """
    if reference <= 0.0:
        raise ValueError(f"reference play rate must be positive, got {reference}")
    return min(1.0, max(0.0, emp_play / reference))


def _reference_play_rate(all_pct: pl.DataFrame, bucketed: pl.DataFrame) -> float | None:
    """Play rate of unflagged rows (gate 1.0), else of bucket 100, else None.

    Unflagged = no effective chance and status neither doubtful nor
    unavailable; ``chance`` gives exactly these rows a 1.0 gate (news aside).
    """
    unflagged = all_pct.filter(
        pl.col("_chance_pct").is_null()
        & ~pl.col("status").is_in([*UNAVAILABLE, _DOUBTFUL]).fill_null(False)
    )
    if unflagged.height == 0:
        unflagged = bucketed.filter(pl.col("bucket") == _FULL_BUCKET)
    if unflagged.height == 0:
        return None
    rate = _series_mean((unflagged["minutes"] > 0).cast(pl.Float64))
    return rate if rate > 0.0 else None


def _series_mean(series: pl.Series) -> float:
    """Mean of a float series, treating an empty/null mean as 0."""
    value = series.mean()
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _status_at_deadline(view: PITView, stats: pl.DataFrame) -> pl.DataFrame:
    """Attach PIT status / chance columns as of each appearance's GW deadline."""
    deadlines = (
        view.latest("gameweeks", ["season", "gw"])
        .select("season", "gw", "deadline_time")
        .collect()
    )
    status_lf = view.table("player_status")
    status_cols = [
        "season",
        "player_key",
        "status",
        "chance_of_playing",
        "available_at",
    ]
    schema_names = status_lf.collect_schema().names()
    if "chance_of_playing_this_round" in schema_names:
        status_cols.append("chance_of_playing_this_round")
    status = (
        status_lf.select(status_cols)
        .collect()
        .sort(["season", "player_key", "available_at"])
    )
    with_deadline = stats.join(
        deadlines, on=["season", "gw"], how="left", validate="m:1"
    )
    if status.is_empty() or "deadline_time" not in with_deadline.columns:
        return stats.head(0)
    ordered = with_deadline.sort(["season", "player_key", "deadline_time"])
    return ordered.join_asof(
        status,
        left_on="deadline_time",
        right_on="available_at",
        by=["season", "player_key"],
        strategy="backward",
        check_sortedness=False,
    )

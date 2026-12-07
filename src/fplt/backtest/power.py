"""Power estimate for a paired per-GW A/B window (model review B5).

Most levers move player RMSE by about 1e-3, inside the noise of one season,
so a window that cannot detect the effect a lever could plausibly have only
burns a run. Preflight and ``promote-eval --dry-run`` now report the smallest
effect the window detects:

    detectable = (z_{1 - alpha/2} + z_{power}) * sd(d_t) / sqrt(n)

for the paired per-GW differences ``d_t`` of a previous control-vs-treatment
run on that window (normal approximation to the two-sided paired test). When
no paired run exists, ``d_t`` is unknown, and the control's own per-GW loss
variance gives an upper bound: ``sd(d_t) <= sqrt(2) * sd(loss_t)`` when the two
arms are uncorrelated (paired arms share each GW's noise, so the real paired
series is usually far tighter). ``n`` is the number of GWs the planned window
pairs.

Previous runs are read from the local runs catalog: succeeded ``backtest``
predict runs whose ``spec_label`` is the ModelSpec name, restricted to the
window (latest run wins per GW). Nothing is fitted.

The standard error is the plain iid one. Per-GW losses are mildly
autocorrelated; the gate's HAC interval can be wider, so treat the estimate as
optimistic by a few percent.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist, stdev
from typing import Any, Literal

import polars as pl

from fplt.backtest.intervals import MetricName, loss_differential, per_gw_losses

PowerSource = Literal["paired", "control_only"]


@dataclass(frozen=True)
class PowerEstimate:
    """Smallest effect a window detects at the requested power."""

    metric: str
    source: PowerSource
    n_gw: int
    sd_diff: float
    se: float
    detectable_effect: float
    alpha: float
    power: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (``summary.json`` / ``audit.json``)."""
        return {
            "metric": self.metric,
            "source": self.source,
            "n_gw": self.n_gw,
            "sd_diff": self.sd_diff,
            "se": self.se,
            "detectable_effect": self.detectable_effect,
            "alpha": self.alpha,
            "power": self.power,
            "message": self.describe(),
        }

    def describe(self) -> str:
        """Return the one-line preflight message."""
        basis = (
            f"paired per-GW series of a previous run, n={self.n_gw}"
            if self.source == "paired"
            else (
                f"upper bound from the control's per-GW variance, n={self.n_gw}; "
                "no paired run on this window"
            )
        )
        return (
            f"power: this window detects Δ{_label(self.metric)} >= "
            f"{self.detectable_effect:.4g} at {self.power:.0%} power "
            f"(alpha {self.alpha:g}; {basis})"
        )


def _label(metric: str) -> str:
    return metric.upper() if metric in {"rmse", "mae"} else metric


def _z_sum(alpha: float, power: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")
    unit = NormalDist()
    return unit.inv_cdf(1.0 - alpha / 2.0) + unit.inv_cdf(power)


def detectable_effect(
    diffs: Sequence[float],
    *,
    n_gw: int | None = None,
    metric: str = "rmse",
    alpha: float = 0.05,
    power: float = 0.8,
) -> PowerEstimate:
    """Return the detectable effect from paired per-GW differences.

    Args:
        diffs: Paired per-GW ``d_t`` (any sign convention; only spread matters).
        n_gw: GWs the planned window will pair (default ``len(diffs)``).
        metric: Metric label for the message.
        alpha: Two-sided type-I rate.
        power: Target power.

    Returns:
        ``PowerEstimate`` with ``source="paired"``.

    Raises:
        ValueError: Fewer than 2 values, ``n_gw < 2``, or alpha / power
            outside (0, 1).
    """
    values = [float(x) for x in diffs]
    if len(values) < 2:
        raise ValueError(f"need >= 2 paired GWs, got {len(values)}")
    n = _planned_n(values, n_gw)
    sd = stdev(values)
    se = sd / math.sqrt(n)
    return PowerEstimate(
        metric=metric,
        source="paired",
        n_gw=n,
        sd_diff=sd,
        se=se,
        detectable_effect=_z_sum(alpha, power) * se,
        alpha=alpha,
        power=power,
    )


def detectable_effect_control_only(
    losses: Sequence[float],
    *,
    n_gw: int | None = None,
    metric: str = "rmse",
    alpha: float = 0.05,
    power: float = 0.8,
) -> PowerEstimate:
    """Return an upper-bound detectable effect from the control's per-GW losses.

    Args:
        losses: Control per-GW loss series (e.g. per-GW RMSE).
        n_gw: GWs the planned window will pair (default ``len(losses)``).
        metric: Metric label for the message.
        alpha: Two-sided type-I rate.
        power: Target power.

    Returns:
        ``PowerEstimate`` with ``source="control_only"``.

    Raises:
        ValueError: Fewer than 2 losses, ``n_gw < 2``, or bad alpha / power.
    """
    values = [float(x) for x in losses]
    if len(values) < 2:
        raise ValueError(f"need >= 2 control GWs, got {len(values)}")
    n = _planned_n(values, n_gw)
    sd = math.sqrt(2.0) * stdev(values)
    se = sd / math.sqrt(n)
    return PowerEstimate(
        metric=metric,
        source="control_only",
        n_gw=n,
        sd_diff=sd,
        se=se,
        detectable_effect=_z_sum(alpha, power) * se,
        alpha=alpha,
        power=power,
    )


def _planned_n(values: Sequence[float], n_gw: int | None) -> int:
    n = len(values) if n_gw is None else int(n_gw)
    if n < 2:
        raise ValueError(f"n_gw must be >= 2, got {n}")
    return n


def prior_window_losses(
    data_dir: Path,
    model_name: str,
    *,
    seasons: Sequence[str],
    from_gw: int,
    to_gw: int,
    metric: MetricName = "rmse",
    horizon: int = 1,
) -> pl.DataFrame:
    """Return per-GW losses of earlier backtest runs of ``model_name`` on a window.

    Reads succeeded ``backtest`` predict runs labelled ``model_name`` from the
    runs catalog, scores each run's ledger rows inside the window with
    ``intervals.per_gw_losses`` and keeps the latest run per GW.

    Args:
        data_dir: Local data root.
        model_name: ModelSpec name (catalog ``spec_label``).
        seasons: Window seasons.
        from_gw: First target GW.
        to_gw: Last target GW.
        metric: Per-GW metric.
        horizon: Prediction horizon.

    Returns:
        ``target_season``, ``target_gw``, ``loss`` (empty when no prior run).
    """
    from fplt.store import Store

    store = Store(data_dir)
    empty = pl.DataFrame(
        schema={
            "target_season": pl.Utf8(),
            "target_gw": pl.Int64(),
            "loss": pl.Float64(),
        }
    )
    runs = store.runs(spec_name=model_name, run_type="predict")
    if runs.is_empty():
        return empty
    runs = runs.filter(
        (pl.col("mode") == "backtest") & pl.col("as_of_season").is_in(list(seasons))
    ).sort("run_id")
    frames: list[pl.DataFrame] = []
    for row in runs.iter_rows(named=True):
        ledger = store.ledger(runs=[str(row["run_id"])]).filter(
            pl.col("target_season").is_in(list(seasons))
            & pl.col("target_gw").is_between(from_gw, to_gw)
        )
        losses = per_gw_losses(
            ledger, model_id=str(row["model_id"]), metric=metric, horizon=horizon
        )
        if not losses.is_empty():
            frames.append(losses)
    if not frames:
        return empty
    return (
        pl.concat(frames)
        .unique(subset=["target_season", "target_gw"], keep="last", maintain_order=True)
        .sort("target_season", "target_gw")
    )


def window_power_estimate(
    data_dir: Path,
    *,
    control: str,
    treatment: str,
    seasons: Sequence[str],
    from_gw: int,
    to_gw: int,
    alpha: float = 0.05,
    power: float = 0.8,
    metric: MetricName = "rmse",
) -> PowerEstimate | None:
    """Estimate the window's detectable effect from earlier runs (no fitting).

    Paired when earlier runs of both arms share at least 2 GWs in the window,
    else the control-only upper bound. ``n`` is the planned window's GW count.

    Args:
        data_dir: Local data root.
        control: Control ModelSpec name.
        treatment: Treatment ModelSpec name.
        seasons: Window seasons.
        from_gw: First target GW.
        to_gw: Last target GW.
        alpha: Two-sided type-I rate.
        power: Target power.
        metric: Per-GW metric.

    Returns:
        ``PowerEstimate``, or ``None`` when the control has fewer than 2 prior
        GWs in the window (or the planned window has fewer than 2 GWs).
    """
    n_planned = len(seasons) * (int(to_gw) - int(from_gw) + 1)
    if n_planned < 2:
        return None

    def _losses(name: str) -> pl.DataFrame:
        return prior_window_losses(
            data_dir,
            name,
            seasons=seasons,
            from_gw=from_gw,
            to_gw=to_gw,
            metric=metric,
        )

    ctrl = _losses(control)
    if ctrl.height < 2:
        return None
    trt = _losses(treatment)
    diffs = loss_differential(ctrl, trt)
    if diffs.size >= 2:
        return detectable_effect(
            diffs.tolist(), n_gw=n_planned, metric=metric, alpha=alpha, power=power
        )
    return detectable_effect_control_only(
        ctrl["loss"].to_list(), n_gw=n_planned, metric=metric, alpha=alpha, power=power
    )


def format_power(estimate: PowerEstimate | None) -> str:
    """Render the power line appended to a promote-eval plan / preflight."""
    if estimate is None:
        return (
            "\n  power: no earlier backtest run of the control on this window; "
            "no detectable-effect estimate"
        )
    return f"\n  {estimate.describe()}"


def min_effect_warning(estimate: PowerEstimate, min_effect: float) -> str | None:
    """Warn when a pre-registered ``min_effect`` is below what the window detects.

    Args:
        estimate: Window power estimate.
        min_effect: The gate's minimum effect of interest (same metric units).

    Returns:
        Warning text, or ``None`` when ``min_effect`` is detectable.
    """
    if min_effect >= estimate.detectable_effect:
        return None
    return (
        f"gate min_effect {min_effect:g} is below the detectable "
        f"Δ{_label(estimate.metric)} {estimate.detectable_effect:.4g} at "
        f"{estimate.power:.0%} power: the run will most likely end inconclusive. "
        "Lengthen the window (more seasons / GWs) or gate on a higher-power metric."
    )


def guardrail_margin_warning(
    estimate: PowerEstimate, max_worsening: float
) -> str | None:
    """Warn when a guardrail's margin is below what the window resolves.

    A guardrail passes when its interval's lower bound clears
    ``-max_worsening``. With no true change, that happens with probability
    ``Φ(max_worsening / se - z_{1-alpha/2})``, so the margin needs to be at
    least the detectable effect for the guardrail to pass at the target power.
    Below it, the guardrail mostly stays unresolved (an ``inconclusive``
    verdict) unless the treatment clearly improves the metric.

    Args:
        estimate: Window power estimate for the guardrail's metric.
        max_worsening: The guardrail's margin (same metric units).

    Returns:
        Warning text, or ``None`` when the margin is resolvable.
    """
    if max_worsening >= estimate.detectable_effect:
        return None
    return (
        f"guardrail {estimate.metric} max_worsening {max_worsening:g} is below "
        f"the detectable Δ{_label(estimate.metric)} "
        f"{estimate.detectable_effect:.4g} at {estimate.power:.0%} power: with "
        "no real change it will most likely stay unresolved (inconclusive) "
        "unless the treatment clearly improves it. Lengthen the window or "
        "widen the margin before the run."
    )


def non_inferiority_margin_warning(
    estimate: PowerEstimate, margin: float
) -> str | None:
    """Warn when a correctness-track margin is below what the window resolves.

    Same rule as ``guardrail_margin_warning`` (G1 / E1): with no true change
    the interval clears ``-margin`` with probability
    ``Φ(margin / se - z_{1-alpha/2})``, so the margin must be at least the
    detectable effect for a non-inferior fix to pass at the target power.

    Args:
        estimate: Window power estimate for the metric.
        margin: ``loop.non_inferiority_margin`` for that metric.

    Returns:
        Warning text, or ``None`` when the margin is resolvable.
    """
    if margin >= estimate.detectable_effect:
        return None
    return (
        f"non-inferiority margin {margin:g} on {estimate.metric} is below the "
        f"detectable Δ{_label(estimate.metric)} {estimate.detectable_effect:.4g} "
        f"at {estimate.power:.0%} power: a fix that changes nothing would most "
        "likely end inconclusive. Lengthen the window or gate on a "
        "higher-power metric."
    )


__all__ = [
    "PowerEstimate",
    "PowerSource",
    "detectable_effect",
    "detectable_effect_control_only",
    "format_power",
    "guardrail_margin_warning",
    "min_effect_warning",
    "non_inferiority_margin_warning",
    "prior_window_losses",
    "window_power_estimate",
]

"""Proper scores for discrete points PMFs: RPS, log score, MSE of the mean.

Joins outcomes only on ``(player_key, fixture_id)`` (PIT-safe). Bins match
official ``points_pmf`` (−5…30+). Shared by error attribution and #395.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fplt.store.points_pmf import POINTS_PMF_MAX, POINTS_PMF_MIN

LOG_SCORE_FLOOR = 1e-15
_WIDTH = POINTS_PMF_MAX - POINTS_PMF_MIN + 1
FloatArray = NDArray[np.floating]


def _clip(y: int) -> int:
    return int(min(POINTS_PMF_MAX, max(POINTS_PMF_MIN, y)))


def dense_pmf(bins: NDArray[np.integer], probs: FloatArray) -> FloatArray:
    """Collapse a sparse ``(points_bin, probability)`` PMF onto −5…30 bins.

    The edge bins mean "−5 or less" and "30+", as in official ``points_pmf``
    binning and in the scorers, which clip the realised ``y`` the same way.
    So mass outside the grid is folded into the nearest edge bin rather than
    dropped: dropping it and renormalising would move a player's 40-point
    tail onto his low bins and shrink the mean and ``p_haul``. Folding is
    exact for the clipped variable the scorers compare against, so it is not
    a fallback; official PMFs are already clipped and are unchanged by it.
    The result is renormalised to sum to 1 (all zeros when the input has no
    mass).

    Args:
        bins: Integer points bins, possibly repeated or outside −5…30.
        probs: Non-negative mass per bin, same length as ``bins``.

    Returns:
        A length-36 dense PMF on −5…30.
    """
    dense = np.zeros(_WIDTH, dtype=np.float64)
    for bin_k, prob in zip(bins.tolist(), probs.tolist(), strict=True):
        dense[_clip(int(bin_k)) - POINTS_PMF_MIN] += float(prob)
    total = float(dense.sum())
    if total > 0.0:
        dense /= total
    return dense


def _dense_pmf(bins: NDArray[np.integer], probs: FloatArray) -> FloatArray:
    return dense_pmf(bins, probs)


def randomised_pit(pmf: FloatArray, y: int, rng: np.random.Generator) -> float:
    """Randomised PIT ``F̂(y−1) + V·p̂(y)`` with ``V ~ U(0,1)`` (Czado et al.).

    The result is clamped to ``[0, 1]``: a dense PMF whose mass sums to
    ``1 + ε`` (float round-off) would otherwise yield ``u = 1.0000000000000002``
    and fail ``ForecastScoresSchema`` (first real experiment run, stage 1).
    """
    dense = np.asarray(pmf, dtype=np.float64).reshape(-1)
    if dense.shape != (_WIDTH,):
        raise ValueError(f"pmf must have length {_WIDTH}, got {dense.shape}")
    idx = _clip(y) - POINTS_PMF_MIN
    cdf_before = 0.0 if idx == 0 else float(np.sum(dense[:idx]))
    u = cdf_before + float(rng.uniform()) * float(dense[idx])
    return float(min(1.0, max(0.0, u)))


def pmf_event_probs(pmf: FloatArray) -> dict[str, float]:
    """Derive haul / blank (and played proxies) from a dense points PMF.

    Probabilities are clamped to ``[0, 1]`` so round-off in PMF mass cannot
    breach the ``ForecastScoresSchema`` bounds.
    """
    dense = np.asarray(pmf, dtype=np.float64).reshape(-1)
    if dense.shape != (_WIDTH,):
        raise ValueError(f"pmf must have length {_WIDTH}, got {dense.shape}")
    bins = np.arange(POINTS_PMF_MIN, POINTS_PMF_MAX + 1)
    # Tail sums of a PMF whose mass is 1 + eps (float round-off) can reach
    # 1.0000000000000002, which fails ``ForecastScoresSchema`` (``le=1.0``);
    # second real experiment run, stage 1, ``p_blank`` on a one-bin PMF.
    return {
        "p_haul": _unit(float(np.sum(dense[bins >= 10]))),
        "p_blank": _unit(float(np.sum(dense[bins <= 2]))),
        "mu_hat": float(np.dot(bins.astype(np.float64), dense)),
    }


def _unit(value: float) -> float:
    """Clamp a probability to ``[0, 1]`` (float round-off guard)."""
    return float(min(1.0, max(0.0, value)))


def discrete_rps(pmf: FloatArray, y: int) -> float:
    """Ranked probability score Σₖ (F̂(k) − 𝟙{y ≤ k})² on points bins."""
    dense = np.asarray(pmf, dtype=np.float64).reshape(-1)
    if dense.shape != (_WIDTH,):
        raise ValueError(f"pmf must have length {_WIDTH}, got {dense.shape}")
    cdf = np.cumsum(dense)
    observed = (np.arange(POINTS_PMF_MIN, POINTS_PMF_MAX + 1) >= _clip(y)).astype(
        np.float64
    )
    return float(np.sum((cdf - observed) ** 2))


def log_score_pmf(pmf: FloatArray, y: int, *, floor: float = LOG_SCORE_FLOOR) -> float:
    """``-log(max(p̂(y), floor))`` on the official points bins."""
    dense = np.asarray(pmf, dtype=np.float64).reshape(-1)
    if dense.shape != (_WIDTH,):
        raise ValueError(f"pmf must have length {_WIDTH}, got {dense.shape}")
    return float(-np.log(max(float(dense[_clip(y) - POINTS_PMF_MIN]), floor)))


def mse_mean_pmf(pmf: FloatArray, y: int) -> float:
    """``(μ̂ − y)²`` with ``μ̂ = Σ k · p̂(k)``."""
    dense = np.asarray(pmf, dtype=np.float64).reshape(-1)
    if dense.shape != (_WIDTH,):
        raise ValueError(f"pmf must have length {_WIDTH}, got {dense.shape}")
    bins = np.arange(POINTS_PMF_MIN, POINTS_PMF_MAX + 1, dtype=np.float64)
    return float((float(np.dot(bins, dense)) - float(y)) ** 2)


def score_points_pmf(pmf: pl.DataFrame, outcomes: pl.DataFrame) -> pl.DataFrame:
    """Score each player–fixture PMF against that fixture's realised points.

    Blank GWs yield no rows; DGWs keep one row per fixture. Pass-through
    slice columns from ``outcomes`` when present.
    """
    pts_col = "pts" if "pts" in outcomes.columns else "actual_pts"
    if pts_col not in outcomes.columns:
        raise ValueError("outcomes must include pts or actual_pts")
    required = {"player_key", "fixture_id", "points_bin", "probability"}
    missing = required - set(pmf.columns)
    if missing:
        raise ValueError(f"pmf missing columns: {sorted(missing)}")

    keep = [
        c
        for c in (
            "model_id",
            "season",
            "gw",
            "target_season",
            "target_gw",
            "position",
            "price_band",
            "player_key",
            "fixture_id",
            pts_col,
        )
        if c in outcomes.columns
    ]
    # One join on the player–fixture grain. The previous loop filtered
    # ``scored_out`` once per PMF group (a collect per pair). ``unique``
    # still keeps the first outcome row, and PMF columns other than the
    # bins never overwrite that row.
    scored_out = outcomes.select(keep).unique(
        subset=["player_key", "fixture_id"], keep="first"
    )
    joined = pmf.select(["player_key", "fixture_id", "points_bin", "probability"]).join(
        scored_out,
        on=["player_key", "fixture_id"],
        how="inner",
        validate="m:1",
    )
    rows: list[dict[str, object]] = []
    for keys, group in joined.group_by(["player_key", "fixture_id"]):
        player_key, fixture_id = int(keys[0]), int(keys[1])  # type: ignore[index]
        y = int(group[pts_col][0])
        dense = _dense_pmf(
            group["points_bin"].to_numpy(), group["probability"].to_numpy()
        )
        row: dict[str, object] = {
            "player_key": player_key,
            "fixture_id": fixture_id,
            "rps": discrete_rps(dense, y),
            "log_score": log_score_pmf(dense, y),
            "mse_mean": mse_mean_pmf(dense, y),
        }
        for col in keep:
            if col not in ("player_key", "fixture_id", pts_col):
                row[col] = group[col][0]
        if "season" not in row and "target_season" in group.columns:
            row["season"] = group["target_season"][0]
        if "gw" not in row and "target_gw" in group.columns:
            row["gw"] = group["target_gw"][0]
        rows.append(row)
    if not rows:
        return pl.DataFrame(
            schema={
                "player_key": pl.Int64(),
                "fixture_id": pl.Int64(),
                "rps": pl.Float64(),
                "log_score": pl.Float64(),
                "mse_mean": pl.Float64(),
            }
        )
    return pl.DataFrame(rows)

"""Synthetic season for the post-GW attribution / signal-screen drivers (#495).

``build_world`` writes the store tables, T-90m official pointers with stored
component tables, and returns a ``forecast_scores`` frame whose residuals
depend on the player's recent minutes (so the signal screen has something
to find). Everything is deterministic in ``seed``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from fplt.backtest.forecast_scores import empty_forecast_scores
from fplt.data.store import DataStore
from fplt.schemas.run_components import (
    COMPONENT_INVOLVEMENT_COLUMNS,
    COMPONENT_MINUTES_COLUMNS,
    COMPONENT_SCORELINE_COLUMNS,
)
from fplt.store.official import official_checkpoint_dir
from fplt.store.runs import run_dir

SEASON = "2024-25"
MODEL_ID = "rolling_mean_v1"
LINE = "primary"
_START = datetime(2024, 7, 1, tzinfo=UTC)
_KICK0 = datetime(2024, 8, 17, 14, tzinfo=UTC)
_POSITIONS = ("GK", "DEF", "DEF", "MID", "FWD")


def _kick(gw: int) -> datetime:
    return _KICK0 + timedelta(days=7 * (gw - 1))


def build_world(
    root: Path,
    *,
    gws: int,
    fixtures: int = 2,
    per_side: int = 5,
    components: bool = True,
    full_outputs: bool = False,
    seed: int = 0,
) -> pl.DataFrame:
    """Write a synthetic season under ``root`` and return its forecast scores.

    Args:
        root: Data dir.
        gws: Gameweeks 1..``gws`` (all data-checked, all with outcomes).
        fixtures: Fixtures per gameweek.
        per_side: Players per team.
        components: Also write T-90m pointers + component tables per GW.
        full_outputs: Also write ``scoreline_pmf`` / ``minutes_pmf`` / ``other``.
        seed: RNG seed.

    Returns:
        ``ForecastScoresSchema`` frame covering every GW.
    """
    rng = np.random.default_rng(seed)
    store = DataStore(root)
    gw_list = list(range(1, gws + 1))
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [SEASON] * gws,
                "gw": gw_list,
                "deadline_time": [_kick(g) - timedelta(days=1) for g in gw_list],
                "finished": [True] * gws,
                "data_checked": [True] * gws,
                "available_at": [_START] * gws,
                "source": ["fpl_api"] * gws,
            }
        ),
    )
    teams = list(range(1, 2 * fixtures + 1))
    players = [
        (t * 100 + i, t, _POSITIONS[i % len(_POSITIONS)])
        for t in teams
        for i in range(per_side)
    ]
    store.write(
        "players",
        pl.DataFrame(
            {
                "season": [SEASON] * len(players),
                "player_key": [p[0] for p in players],
                "element_id": list(range(len(players))),
                "team_key": [p[1] for p in players],
                "position": [p[2] for p in players],
                "web_name": ["p"] * len(players),
                "available_at": [_START] * len(players),
                "source": ["fpl_api"] * len(players),
            }
        ),
    )
    fx: list[dict[str, object]] = []
    for g in gw_list:
        for f in range(fixtures):
            fx.append(
                {
                    "season": SEASON,
                    "fixture_id": g * 100 + f,
                    "gw": g,
                    "team_h_key": 2 * f + 1,
                    "team_a_key": 2 * f + 2,
                    "kickoff_time": _kick(g),
                    "team_h_score": int(rng.integers(0, 4)),
                    "team_a_score": int(rng.integers(0, 3)),
                    "finished": True,
                    "available_at": _START,
                    "source": "fpl_api",
                }
            )
    fixtures_df = pl.DataFrame(fx)
    store.write("fixtures", fixtures_df)
    store.write(
        "fixture_outcomes",
        fixtures_df.select(
            "season",
            "gw",
            "fixture_id",
            "team_h_key",
            "team_a_key",
            "team_h_score",
            "team_a_score",
            available_at=pl.col("kickoff_time") + timedelta(hours=3),
            schema_version=pl.lit(1),
            source=pl.lit("fpl_api"),
        ),
    )
    stats: list[dict[str, object]] = []
    prior: dict[int, list[int]] = {}
    scores: list[dict[str, object]] = []
    for row in fx:
        g, fid = int(row["gw"]), int(row["fixture_id"])  # type: ignore[call-overload]
        for pk, tk, pos in players:
            if tk not in (row["team_h_key"], row["team_a_key"]):
                continue
            minutes = int(rng.choice([0, 30, 70, 90], p=[0.1, 0.1, 0.2, 0.6]))
            goals = int(minutes > 0 and rng.random() < 0.15)
            pts = (2 if minutes >= 60 else int(minutes > 0)) + 4 * goals
            recent = sum(prior.get(pk, [])[-3:])
            stats.append(
                {
                    "season": SEASON,
                    "gw": g,
                    "player_key": pk,
                    "fixture_id": fid,
                    "minutes": minutes,
                    "total_points": pts,
                    "available_at": _kick(g) + timedelta(hours=3),
                    "source": "fpl_api",
                    "_tk": tk,
                    "_pos": pos,
                    "_goals": goals,
                    "_recent": recent,
                }
            )
            prior.setdefault(pk, []).append(minutes)
    stats_df = pl.DataFrame(stats)
    store.write(
        "player_fixture_stats",
        stats_df.select(
            "season",
            "gw",
            "player_key",
            "fixture_id",
            "minutes",
            "total_points",
            "available_at",
            "source",
        ),
    )
    store.write(
        "player_fixture_outcomes",
        stats_df.select(
            "season",
            "gw",
            "fixture_id",
            "player_key",
            team_key=pl.col("_tk"),
            pts=pl.col("total_points"),
            minutes=pl.col("minutes"),
            goals=pl.col("_goals"),
            assists=pl.lit(0),
            clean_sheets=pl.lit(0),
            available_at=pl.col("available_at"),
            schema_version=pl.lit(1),
            source=pl.lit("fpl_api"),
        ),
    )
    for r in stats_df.iter_rows(named=True):
        mu = 2.0
        y = int(max(0, round(mu + 0.05 * r["_recent"] + rng.normal(0, 1.0))))
        scores.append(_score_row(r, mu_hat=mu, y=y))
    if components:
        _write_components(root, stats_df, fixtures_df, gw_list, full_outputs)
    return pl.DataFrame(scores, schema=empty_forecast_scores().schema)


def _score_row(r: dict[str, object], *, mu_hat: float, y: int) -> dict[str, object]:
    base: dict[str, object] = {
        "model_id": MODEL_ID,
        "season": SEASON,
        "gw": r["gw"],
        "player_key": r["player_key"],
        "fixture_id": r["fixture_id"],
        "position": r["_pos"],
        "price_band": "mid",
        "minutes_bucket": "60+",
        "y": y,
        "mu_hat": mu_hat,
        "rps": 0.1,
        "log_score": 1.0,
        "rps_clim": 0.2,
        "pit_u": 0.5,
        "selected_lines": "",
        "schema_version": 1,
    }
    for name in ("played", "ge60", "goal", "assist", "cs", "haul", "blank"):
        base[f"p_{name}"] = 0.5
        base[f"y_{name}"] = 0
    return base


def _write_components(
    root: Path,
    stats: pl.DataFrame,
    fixtures: pl.DataFrame,
    gw_list: list[int],
    full_outputs: bool = False,
) -> None:
    deadline = _KICK0
    for g in gw_list:
        rid = f"r_pred_{g}"
        keys = {
            "run_id": rid,
            "as_of_season": SEASON,
            "as_of_gw": g,
            "deadline_utc": deadline,
            "target_season": SEASON,
            "target_gw": g,
            "horizon": 1,
            "schema_version": 1,
        }
        mins, inv, score = [], [], []
        pmf_score: list[dict[str, object]] = []
        pmf_mins: list[dict[str, object]] = []
        other_rows: list[dict[str, object]] = []
        for fxr in fixtures.filter(pl.col("gw") == g).iter_rows(named=True):
            fid = int(fxr["fixture_id"])
            k = {**keys, "fixture_id": fid}
            pmf_score.append(
                {**k, "home_goals": 1, "away_goals": 0, "probability": 1.0}
            )
            for tk, opp, home, eg, oeg in (
                (fxr["team_h_key"], fxr["team_a_key"], True, 1.6, 1.0),
                (fxr["team_a_key"], fxr["team_h_key"], False, 1.0, 1.6),
            ):
                score.append(
                    {
                        **k,
                        "team_key": tk,
                        "opponent_team_key": opp,
                        "is_home": home,
                        "team_eg": eg,
                        "opp_eg": oeg,
                        "p_cs": 0.25,
                    }
                )
            for r in stats.filter(pl.col("fixture_id") == fid).iter_rows(named=True):
                base = {**k, "player_key": r["player_key"], "team_key": r["_tk"]}
                mins.append({**base, "xmins": 70.0, "p_played": 0.9, "p_60": 0.7})
                for bucket in ("0", "1-59", "60+"):
                    other_rows.append(
                        {
                            **base,
                            "minutes_bucket": bucket,
                            "bonus": 0.25,
                            "saves": 0.0,
                            "cards": 0.0,
                            "defensive_contribution": 0.25,
                            "other": 0.0,
                            "total": 0.5,
                        }
                    )
                for bin_ in (60, 90):
                    pmf_mins.append({**base, "minutes_bin": bin_, "probability": 0.5})
                inv.append(
                    {
                        **base,
                        "goal_weight": 0.2,
                        "assist_weight": 0.2,
                        "exp_goals": 0.2,
                        "exp_assists": 0.2,
                        "exp_goals_method": "sim_mean",
                    }
                )
        comp = run_dir(root, rid) / "predictions" / "components"
        comp.mkdir(parents=True)
        pl.DataFrame(mins, schema=COMPONENT_MINUTES_COLUMNS).write_parquet(
            comp / "minutes.parquet"
        )
        pl.DataFrame(inv, schema=COMPONENT_INVOLVEMENT_COLUMNS).write_parquet(
            comp / "involvement.parquet"
        )
        pl.DataFrame(score, schema=COMPONENT_SCORELINE_COLUMNS).write_parquet(
            comp / "scoreline.parquet"
        )
        if full_outputs:
            pl.DataFrame(pmf_score).write_parquet(comp / "scoreline_pmf.parquet")
            pl.DataFrame(pmf_mins).write_parquet(comp / "minutes_pmf.parquet")
            pl.DataFrame(other_rows).write_parquet(comp / "other.parquet")
        base_dir = official_checkpoint_dir(
            root, season=SEASON, gw=g, checkpoint="T-90m"
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        (base_dir / f"line={LINE}.json").write_text(
            json.dumps({"predict_run_id": rid, "plan_run_id": "r_plan"}),
            encoding="utf-8",
        )

"""Free Hit capture: counterfactual Free Hit gain per week and per grant."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.data.store import DataStore
from fplt.optimise.actuals_guard import MissingRealisedPointsError
from fplt.optimise.chip_report import format_chip_report, run_chip_report
from fplt.optimise.free_hit_capture import (
    FreeHitCaptureError,
    free_hit_capture,
    free_hit_capture_from_data,
)
from fplt.schemas.attainable import FreeHitCaptureSchema
from fplt.scoring.chips import ChipGrant, ChipRules, ChipWindow
from tests.builders import CHIP_WORLD_SEASON, stage_chip_world

_SEASON = "2025-26"
_SLOTS = ("GK", "DEF", "DEF", "MID", "FWD")
# Chip-world keys: club * 10 + slot, clubs 1..6.
_POOL = {
    club * 10 + slot: (pos, club)
    for club in range(1, 7)
    for slot, pos in enumerate(_SLOTS)
}
# Permanent fifteen: clubs 1..5, three each, 2/5/5/3.
_PERM = [10, 11, 13, 20, 21, 23, 31, 33, 34, 41, 43, 44, 51, 53, 54]
_BENCH = {20, 41, 51, 53}
_CAPTAIN, _VICE = 13, 23
# Free Hit squad fielded: 61 (club 6 DEF) in for 11, captained.
_FH_SQUAD = [key for key in _PERM if key != 11] + [61]
_Star = Mapping[int, Mapping[int, tuple[float, int]]]


def _rules(*, one_chip: bool = True, second_freehit: bool = True) -> ChipRules:
    windows = [
        ChipWindow(id="first", start_event=1, stop_event=3),
        ChipWindow(id="second", start_event=4, stop_event=6),
    ]
    grants = [
        ChipGrant(name=name, window=window.id)
        for window in windows
        for name in ("wildcard", "freehit", "bboost", "3xc")
        if second_freehit or name != "freehit" or window.id == "first"
    ]
    return ChipRules(
        one_chip_per_gameweek=one_chip,
        wildcard_keeps_free_transfers=True,
        free_hit_keeps_free_transfers=True,
        windows=windows,
        grants=grants,
    )


def _week(
    gw: int,
    *,
    squad: list[int] = _PERM,
    captain: int = _CAPTAIN,
    chip: str | None = None,
    draft: bool = False,
    sold: list[int] | None = None,
    model_id: str = "policy",
    season: str = _SEASON,
) -> pl.DataFrame:
    """One DecisionSchema gameweek; bench is ``_BENCH`` (or 41.. on FH squads)."""
    keys = list(squad) + list(sold or [])
    return pl.DataFrame(
        {
            "model_id": model_id,
            "season": season,
            "gw": gw,
            "player_key": keys,
            "position": [_POOL[key][0] for key in keys],
            "in_xi": [key in squad and key not in _BENCH for key in keys],
            "captain": [key == captain for key in keys],
            "vice": [key == _VICE for key in keys],
            "bought": [draft or key not in _PERM for key in keys],
            "sold": [key not in squad for key in keys],
            "xpts": 1.0,
            "actual_pts": 1,
            "actual_minutes": 90,
            "hit": 0.0,
            "free_transfers": 1,
            "chip": pl.Series([chip] * len(keys), dtype=pl.Utf8),
        }
    )


def _fh_week(gw: int, **kwargs: Any) -> pl.DataFrame:
    return _week(gw, squad=_FH_SQUAD, captain=61, chip="freehit", sold=[11], **kwargs)


def _inputs(
    gws: range,
    stars: _Star | None = None,
    blank: Mapping[int, set[int]] | None = None,
) -> dict[str, pl.DataFrame]:
    """Forecasts, actuals, candidates: everyone 1 xPt and 1 pt at price 45.

    ``stars[gw][key] = (xpts, pts)`` overrides; ``blank[gw]`` players have no
    forecast and no realised row that week.
    """
    forecasts: list[dict[str, object]] = []
    actuals: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []
    for gw in gws:
        for key, (position, club) in _POOL.items():
            candidates.append(
                {"gw": gw, "player_key": key, "position": position}
                | {"team_key": club, "price": 45}
            )
            if key in (blank or {}).get(gw, set()):
                continue
            xpts, pts = (stars or {}).get(gw, {}).get(key, (1.0, 1))
            forecasts.append(
                {"as_of_gw": gw, "target_gw": gw, "player_key": key, "xpts": xpts}
            )
            # A later deadline's forecast for this week is never read.
            forecasts.append(
                {"as_of_gw": gw - 1, "target_gw": gw, "player_key": key, "xpts": 99.0}
            )
            actuals.append(
                {"gw": gw, "player_key": key, "actual_pts": pts, "actual_minutes": 90}
            )
    return {
        "forecasts": pl.DataFrame(forecasts),
        "actuals": pl.DataFrame(actuals),
        "candidates": pl.DataFrame(candidates),
    }


# GW2: GK 60 forecast and scores 10 -> FH gain 10*2 + 10 - 12 = 18.
# GW3: DEF 61 forecast and scores 6 -> FH gain 6*2 + 10 - 12 = 10.
_STARS: dict[int, dict[int, tuple[float, int]]] = {
    2: {60: (10.0, 10)},
    3: {61: (6.0, 6)},
}


def _run(
    decisions: pl.DataFrame, rules: ChipRules | None = None, **kw: Any
) -> pl.DataFrame:
    inputs = _inputs(range(1, 7), kw.pop("stars", _STARS), kw.pop("blank", None))
    inputs.update(kw)
    return free_hit_capture(decisions, rules or _rules(), **inputs)


def _row(out: pl.DataFrame, window: str, model_id: str = "policy") -> dict[str, Any]:
    rows = out.filter((pl.col("window") == window) & (pl.col("model_id") == model_id))
    assert rows.height == 1
    return rows.row(0, named=True)


def _season(*weeks: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(weeks)


def test_played_week_best_week_capture_and_actual_gain() -> None:
    out = _run(
        _season(
            _week(1, draft=True),
            _week(2),
            _fh_week(3),
            *(_week(gw) for gw in (4, 5, 6)),
        )
    )
    FreeHitCaptureSchema.validate(out)
    first = _row(out, "first")
    assert first["chip"] == "freehit"
    assert first["held"] is True
    assert (first["played_gw"], first["gain_at_played"]) == (3, 10)
    assert (first["best_gw"], first["best_gain"]) == (2, 18)
    assert first["capture"] == pytest.approx(10 / 18)
    # Fielded FH squad: 6*2 + 10 = 22; permanent (GW2's fifteen) scores 12.
    assert first["actual_gain_at_played"] == 10
    second = _row(out, "second")
    assert (second["played_gw"], second["best_gain"]) == (None, 0)
    assert second["capture"] is None
    assert second["actual_gain_at_played"] is None


def test_expired_unplayed_grant_has_zero_capture() -> None:
    out = _run(_season(*(_week(gw, draft=gw == 1) for gw in range(1, 7))))
    first = _row(out, "first")
    assert (first["played_gw"], first["gain_at_played"]) == (None, None)
    assert (first["best_gw"], first["best_gain"], first["capture"]) == (2, 18, 0.0)


def test_grant_not_held_has_null_capture() -> None:
    out = _run(_season(*(_week(gw) for gw in range(2, 7))))
    first = _row(out, "first")
    assert first["held"] is False
    assert first["best_gain"] == 18
    assert first["capture"] is None
    assert _row(out, "second")["held"] is True


def test_free_hit_in_the_first_week_after_the_draft() -> None:
    """GW1 (draft) is never eligible, even with a huge star forecast."""
    stars = {1: {64: (50.0, 50)}, **_STARS}
    out = _run(_season(_week(1, draft=True), _fh_week(2), _week(3)), stars=stars)
    first = _row(out, "first")
    assert (first["played_gw"], first["gain_at_played"]) == (2, 18)
    assert (first["best_gw"], first["capture"]) == (2, 1.0)
    # Fielded squad has 61 (scores 1 in GW2) captained: 12 - 12.
    assert first["actual_gain_at_played"] == 0


def test_free_hit_without_an_earlier_ledger_week_raises() -> None:
    with pytest.raises(FreeHitCaptureError, match="policy 2025-26 GW2: Free Hit"):
        _run(_season(_fh_week(2), _week(3)))


def test_back_to_back_free_hits_use_the_last_permanent_fifteen() -> None:
    """GW3 and GW4 Free Hits: GW4's permanent fifteen is GW2's, not GW3's."""
    stars = {**_STARS, 4: {61: (6.0, 6)}}
    out = _run(
        _season(_week(1, draft=True), _week(2), _fh_week(3), _fh_week(4), _week(5)),
        stars=stars,
    )
    second = _row(out, "second")
    assert (second["played_gw"], second["gain_at_played"]) == (4, 10)
    assert second["actual_gain_at_played"] == 10


def test_other_chip_weeks_follow_one_chip_per_gameweek() -> None:
    weeks = _season(_week(1, draft=True), _week(2, chip="bboost"), _week(3))
    assert _row(_run(weeks), "first")["best_gw"] == 3
    assert _row(_run(weeks, _rules(one_chip=False)), "first")["best_gw"] == 2


def test_blank_players_score_zero_and_are_autosubbed() -> None:
    """GW2: the three owned forwards blank; two are autosubbed by defenders.

    Permanent: 8 starters + 2 subs + captain = 11. Free Hit: 12. Gain 1.
    """
    out = _run(
        _season(_week(1, draft=True), _week(2), _week(3)),
        stars={},
        blank={2: {34, 44, 54}},
    )
    first = _row(out, "first")
    assert (first["best_gw"], first["best_gain"]) == (2, 1)


def test_window_without_an_eligible_week_has_no_row() -> None:
    out = _run(_season(_week(1, draft=True), _week(4), _week(5)))
    assert out["window"].to_list() == ["second"]


def test_rows_per_model_and_empty_input() -> None:
    weeks = [_week(gw, draft=gw == 1) for gw in (1, 2, 3)]
    other = [_week(gw, draft=gw == 1, model_id="other") for gw in (1, 2, 3)]
    out = _run(_season(*weeks, *other))
    assert out.select("model_id", "window").rows() == [
        ("other", "first"),
        ("policy", "first"),
    ]
    empty = _run(_week(1).clear())
    assert empty.is_empty()
    assert empty.columns == list(FreeHitCaptureSchema.to_schema().columns)


@pytest.mark.parametrize(
    ("drop", "match"),
    [
        ("forecasts", "GW2: no forecasts made at the deadline"),
        ("actuals", "GW2: no realised points"),
        ("candidates", r"GW2: no candidates \(prices, clubs\)"),
    ],
)
def test_missing_week_inputs_raise(drop: str, match: str) -> None:
    inputs = _inputs(range(1, 7), _STARS)
    week = "target_gw" if drop == "forecasts" else "gw"
    inputs[drop] = inputs[drop].filter(pl.col(week) != 2)
    with pytest.raises(FreeHitCaptureError, match=match):
        free_hit_capture(_season(_week(1, draft=True), _week(2)), _rules(), **inputs)


def test_owned_player_without_price_raises() -> None:
    inputs = _inputs(range(1, 7), _STARS)
    inputs["candidates"] = inputs["candidates"].filter(
        ~((pl.col("gw") == 2) & (pl.col("player_key") == 11))
    )
    with pytest.raises(FreeHitCaptureError, match=r"GW2: no price or club for \[11\]"):
        free_hit_capture(_season(_week(1, draft=True), _week(2)), _rules(), **inputs)


def test_lineup_player_without_position_raises() -> None:
    inputs = _inputs(range(1, 7), _STARS)
    inputs["candidates"] = inputs["candidates"].filter(
        ~((pl.col("gw") == 3) & (pl.col("player_key") == 11))
    )
    with pytest.raises(FreeHitCaptureError, match=r"GW3: no position for \[11\]"):
        free_hit_capture(
            _season(_week(1, draft=True), _week(2), _fh_week(3)), _rules(), **inputs
        )


def test_bad_inputs_raise() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        _run(_week(2).drop("bought"))
    with pytest.raises(ValueError, match="needs one season"):
        _run(_season(_week(2), _week(3, season="2024-25")))
    with pytest.raises(ValueError, match="played 2 times in one window"):
        _run(_season(_week(1, draft=True), _fh_week(2), _fh_week(3)))
    with pytest.raises(ValueError, match="outside every chip window"):
        _run(
            _season(_week(1, draft=True), _week(4), _fh_week(5)),
            _rules(second_freehit=False),
        )


def _prediction_ledger() -> pl.DataFrame:
    """GW1-3 forecasts and actuals; FWD 14 doubles in GW2 (4 + 4 xPts, 5 + 6 pts)."""
    rows: list[dict[str, object]] = []
    for gw in (1, 2, 3):
        for key, (position, _) in _POOL.items():
            fixtures = (
                [(1.0, 1)] if not (gw == 2 and key == 14) else [(4.0, 5), (4.0, 6)]
            )
            for index, (xpts, pts) in enumerate(fixtures):
                rows.append(
                    {
                        "model_id": "m",
                        "as_of_season": CHIP_WORLD_SEASON,
                        "as_of_gw": gw,
                        "target_season": CHIP_WORLD_SEASON,
                        "target_gw": gw,
                        "horizon": 1,
                        "player_key": key,
                        "position": position,
                        "fixture_id": key * 100 + gw * 10 + index,
                        "xpts": xpts,
                        "actual_pts": pts,
                        "actual_minutes": 90,
                    }
                )
    return pl.DataFrame(rows)


def _data_dir(root: Path, monkeypatch: pytest.MonkeyPatch) -> pl.DataFrame:
    """Chip world staged under ``root``, a decision ledger, stubbed predictions."""
    stage_chip_world(root)
    decisions = _season(
        *(
            _week(gw, draft=gw == 1, model_id=mid, season=CHIP_WORLD_SEASON)
            for gw in (1, 2, 3)
            for mid in ("m", "m::chip_optimised")
        )
    )
    path = root / "ledger" / "decisions" / "part.parquet"
    path.parent.mkdir(parents=True)
    decisions.write_parquet(path)
    ledger = _prediction_ledger()
    monkeypatch.setattr(
        "fplt.optimise.free_hit_capture.read_predictions", lambda _root: ledger
    )
    return decisions


def test_from_data_reads_forecasts_actuals_and_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GW2 double: FWD 14 captained scores (5 + 6) * 2 + 10 = 32 vs 12."""
    decisions = _data_dir(tmp_path, monkeypatch)
    rules = ChipRules.for_season(CHIP_WORLD_SEASON)
    out = free_hit_capture_from_data(
        tmp_path, decisions, rules, season=CHIP_WORLD_SEASON
    )
    assert out["model_id"].to_list() == ["m", "m::chip_optimised"]
    row = _row(out, "season", "m")
    assert (row["best_gw"], row["best_gain"], row["held"]) == (2, 20, False)
    empty = free_hit_capture_from_data(
        tmp_path, decisions.clear(), rules, season=CHIP_WORLD_SEASON
    )
    assert empty.is_empty()


def test_from_data_refuses_a_played_fixture_without_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (``meaning``): FWD 14 played GW3 fixture 9, forecast 1430.

    The capture used to score his GW3 as not played and return a gain.
    """
    decisions = _data_dir(tmp_path, monkeypatch)
    rules = ChipRules.for_season(CHIP_WORLD_SEASON)

    def stage(fixture_id: int) -> None:
        DataStore(tmp_path).write(
            "player_fixture_stats",
            pl.DataFrame(
                {
                    "season": [CHIP_WORLD_SEASON],
                    "gw": [3],
                    "player_key": [14],
                    "fixture_id": [fixture_id],
                    "minutes": [90],
                    "total_points": [2],
                    "source": ["test"],
                    "available_at": [
                        datetime(2026, 1, fixture_id % 28 + 1, tzinfo=UTC)
                    ],
                }
            ),
        )

    stage(9)
    with pytest.raises(
        MissingRealisedPointsError, match=r"GW3: .*14 \(played fixture 9\)"
    ):
        free_hit_capture_from_data(tmp_path, decisions, rules, season=CHIP_WORLD_SEASON)


def test_chip_report_free_hit_capture_is_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.cli import main
    from fplt.settings import get_settings

    _data_dir(tmp_path, monkeypatch)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    args = ["chip-report", "--season", CHIP_WORLD_SEASON, "--models", "m"]
    plain = run_chip_report(tmp_path, ["m"], CHIP_WORLD_SEASON)
    assert plain.free_hit is None
    main([*args, "--out", str(tmp_path / "plain")])
    printed = capsys.readouterr().out
    assert (
        printed
        == format_chip_report(plain)
        + "\n"
        + str(tmp_path / "plain" / "chip_report.md")
        + "\n"
    )
    assert not (tmp_path / "plain" / "free_hit_capture.parquet").exists()

    main([*args, "--free-hit-capture", "--out", str(tmp_path / "fh")])
    printed = capsys.readouterr().out
    assert printed.startswith(format_chip_report(plain))
    assert "## Free Hit capture (re-solved; gain when played / best)" in printed
    assert "| m::chip_optimised | season | False |  |  | 2 | 20 |  |  |" in printed
    written = pl.read_parquet(tmp_path / "fh" / "free_hit_capture.parquet")
    assert written.height == 2
    FreeHitCaptureSchema.validate(written)


def test_chip_report_formats_free_hit_capture_to_two_decimals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    _data_dir(tmp_path, monkeypatch)
    report = run_chip_report(tmp_path, ["m"], CHIP_WORLD_SEASON, free_hit_capture=True)
    assert report.free_hit is not None
    held = report.free_hit.with_columns(
        pl.lit(True).alias("held"),
        pl.lit(2).alias("played_gw"),
        pl.lit(10).alias("gain_at_played"),
        pl.lit(0.5).alias("capture"),
        pl.lit(7).alias("actual_gain_at_played"),
    )
    md = format_chip_report(replace(report, free_hit=held))
    assert "| m | season | True | 2 | 10 | 2 | 20 | 0.50 | 7 |" in md

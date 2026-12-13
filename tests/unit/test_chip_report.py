"""Chip-arm report over the decision ledger (``fplt chip-report``)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from fplt.optimise.chip_report import (
    ChipReportError,
    build_chip_report,
    format_chip_report,
    run_chip_report,
    write_chip_report,
)
from fplt.schemas.attainable import ChipCaptureSchema
from fplt.schemas.chip_report import (
    ChipArmGwSchema,
    ChipArmSummarySchema,
    ChipArmTimingSchema,
)
from fplt.scoring.chips import ChipRules

_POSITIONS = ["GK"] + ["DEF"] * 3 + ["MID"] * 4 + ["FWD"] * 3
_BENCH = ["GK", "DEF", "DEF", "MID"]
_SEASON = "2025-26"
_RB = "m::chip_rule_based"


def _week(
    model_id: str,
    gw: int,
    *,
    captain_pts: int = 2,
    bench_pts: int = 0,
    hit: float = 0.0,
    chip: str | None = None,
    season: str = _SEASON,
) -> pl.DataFrame:
    """One DecisionSchema GW: ten XI players on 2, captain (key 11), bench."""
    points = [2] * 10 + [captain_pts] + [bench_pts] * 4
    return pl.DataFrame(
        {
            "model_id": model_id,
            "season": season,
            "gw": gw,
            "player_key": list(range(1, 16)),
            "position": _POSITIONS + _BENCH,
            "in_xi": [i < 11 for i in range(15)],
            "captain": [i == 10 for i in range(15)],
            "vice": [i == 9 for i in range(15)],
            "bought": False,
            "sold": False,
            "xpts": 2.0,
            "actual_pts": points,
            "actual_minutes": 90,
            "hit": hit,
            "free_transfers": 1,
            "chip": pl.Series([chip] * 15, dtype=pl.Utf8),
        }
    )


def _ledger(base: str = "m") -> pl.DataFrame:
    """GW2-4: off nets 24 each; rule-based 28 (BB) / 20 (-4 hit) / 35 (TC)."""
    arm = f"{base}::chip_rule_based"
    return pl.concat(
        [
            _week(base, 2),
            _week(base, 3),
            _week(base, 4),
            _week(arm, 2, bench_pts=1, chip="bboost"),
            _week(arm, 3, hit=4.0),
            _week(arm, 4, captain_pts=5, chip="3xc"),
        ]
    )


def _rules() -> ChipRules:
    return ChipRules.for_season(_SEASON)


def test_per_gw_diff_and_cumulative_are_exact() -> None:
    report = build_chip_report(_ledger(), ["m"], _rules())
    rb = report.per_gw.filter(pl.col("arm") == "rule_based").sort("gw")
    assert rb["net_points"].to_list() == [28, 20, 35]
    assert rb["control_points"].to_list() == [24, 24, 24]
    assert rb["diff_vs_control"].to_list() == [4, -4, 11]
    assert rb["cum_diff"].to_list() == [4, 0, 11]
    assert rb["hit"].to_list() == [0.0, 4.0, 0.0]
    assert rb["chip"].to_list() == ["bboost", None, "3xc"]
    assert set(rb["model_id"].to_list()) == {_RB}
    off = report.per_gw.filter(pl.col("arm") == "off")
    assert off["diff_vs_control"].to_list() == [0, 0, 0]
    assert off["cum_diff"].to_list() == [0, 0, 0]
    ChipArmGwSchema.validate(report.per_gw)


def test_summary_totals_diffs_and_chips() -> None:
    report = build_chip_report(_ledger(), ["m"], _rules())
    ChipArmSummarySchema.validate(report.summary)
    rows = {r["arm"]: r for r in report.summary.iter_rows(named=True)}
    assert rows["rule_based"]["total_points"] == 83
    assert rows["rule_based"]["diff_vs_control"] == 11
    assert rows["rule_based"]["chips"] == "GW2 bboost, GW4 3xc"
    assert rows["off"]["total_points"] == 72
    assert rows["off"]["diff_vs_control"] == 0
    assert rows["off"]["chips"] == ""
    assert rows["off"]["gameweeks"] == 3
    assert report.summary["arm"].to_list() == ["rule_based", "off"]


def test_other_control_arm_flips_the_sign() -> None:
    report = build_chip_report(_ledger(), ["m"], _rules(), control="rule_based")
    off = report.per_gw.filter(pl.col("arm") == "off").sort("gw")
    assert off["diff_vs_control"].to_list() == [-4, 4, -11]
    assert off["cum_diff"].to_list() == [-4, 0, -11]
    assert "## Per-GW decomposition vs rule_based" in format_chip_report(report)


def test_timing_rows_carry_arm() -> None:
    report = build_chip_report(_ledger(), ["m"], _rules())
    ChipArmTimingSchema.validate(report.timing)
    assert report.timing.columns[:2] == ["model_id", "arm"]
    pairs = set(report.timing.select("arm", "chip").rows())
    assert pairs == {
        ("off", "bboost"),
        ("off", "3xc"),
        ("rule_based", "bboost"),
        ("rule_based", "3xc"),
    }
    played = report.timing.filter(
        (pl.col("arm") == "rule_based") & (pl.col("chip") == "3xc")
    ).row(0, named=True)
    assert (played["played_gw"], played["gain_at_played"]) == (4, 5)
    off = report.timing.filter(pl.col("arm") == "off")
    assert off["played_gw"].null_count() == off.height


def test_markdown_has_headings_and_chip_weeks() -> None:
    text = format_chip_report(build_chip_report(_ledger(), ["m"], _rules()))
    for heading in (
        "## Arm summary (control: off)",
        "## Chip weeks",
        "## Per-GW decomposition vs off",
        "## Chip timing",
    ):
        assert heading in text
    assert f"| m | {_SEASON} | 2 | rule_based | bboost |" in text
    assert f"| m | {_SEASON} | 4 | rule_based | 3xc |" in text
    assert "| m | 3 | rule_based | 20 | 24 | -4 | 0 | 4.0 |  |" in text
    assert "| m | 2 | off |" not in text


def test_two_models_are_concatenated() -> None:
    decisions = pl.concat([_ledger("m"), _ledger("n")])
    report = build_chip_report(decisions, ["m", "n"], _rules())
    assert sorted(report.summary["base_model_id"].unique().to_list()) == ["m", "n"]
    assert report.per_gw.height == 12
    assert report.timing.height == 8


def test_control_missing_raises() -> None:
    with pytest.raises(ChipReportError, match="control arm 'optimised' missing"):
        build_chip_report(_ledger(), ["m"], _rules(), control="optimised")


def test_no_rows_for_model_raises() -> None:
    with pytest.raises(ChipReportError, match="no decision rows for model 'x'"):
        build_chip_report(_ledger(), ["x"], _rules())


def test_empty_model_list_raises() -> None:
    with pytest.raises(ChipReportError, match="non-empty"):
        build_chip_report(_ledger(), [], _rules())


def test_mixed_seasons_raise() -> None:
    decisions = pl.concat([_ledger(), _week("m", 5, season="2024-25")])
    with pytest.raises(ChipReportError, match="one season"):
        build_chip_report(decisions, ["m"], _rules())


def test_two_ids_for_one_arm_raise() -> None:
    decisions = pl.concat([_ledger(), _week("m::chip_off", 2)])
    with pytest.raises(ChipReportError, match="two ledger ids for one arm"):
        build_chip_report(decisions, ["m"], _rules())


def test_arm_gameweeks_must_match_control() -> None:
    decisions = pl.concat([_ledger(), _week(_RB, 5)])
    with pytest.raises(ChipReportError, match="covers gws"):
        build_chip_report(decisions, ["m"], _rules())


def _write_ledger(root: Path, frame: pl.DataFrame) -> None:
    path = root / "ledger" / "decisions" / "part.parquet"
    path.parent.mkdir(parents=True)
    frame.write_parquet(path)


def test_run_resolves_spec_names_and_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_ledger(tmp_path, _ledger())
    monkeypatch.setattr(
        "fplt.optimise.chip_report.load_model_specs",
        lambda: {"named": SimpleNamespace(model_id="m")},
    )
    report = run_chip_report(tmp_path, ["named"], _SEASON)
    assert report.summary.height == 2
    md = write_chip_report(report, tmp_path / "out")
    assert md.read_text(encoding="utf-8").startswith("## Arm summary")
    summary = pl.read_parquet(tmp_path / "out" / "chip_summary.parquet")
    assert summary.equals(report.summary)
    assert pl.read_parquet(tmp_path / "out" / "chip_per_gw.parquet").height == 6
    assert pl.read_parquet(tmp_path / "out" / "chip_timing.parquet").height == 4
    capture = pl.read_parquet(tmp_path / "out" / "chip_capture.parquet")
    assert capture.equals(report.capture)


def test_run_without_season_rows_raises(tmp_path: Path) -> None:
    _write_ledger(tmp_path, _ledger())
    with pytest.raises(ChipReportError, match="no decision rows for season 2024-25"):
        run_chip_report(tmp_path, ["m"], "2024-25", chip_rules_season=_SEASON)


def test_cli_chip_report_prints_and_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.cli import main
    from fplt.settings import get_settings

    _write_ledger(tmp_path, _ledger())
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    out = tmp_path / "report"
    main(
        ["chip-report", "--season", _SEASON, "--models", "m", "--out", str(out)]
        + ["--chip-rules-season", _SEASON, "--control", "off"]
    )
    printed = capsys.readouterr().out
    assert "## Arm summary (control: off)" in printed
    assert str(out / "chip_report.md") in printed
    for name in ("chip_summary", "chip_per_gw", "chip_timing", "chip_capture"):
        assert (out / f"{name}.parquet").exists()


def test_cli_chip_report_error_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.cli import main
    from fplt.settings import get_settings

    _write_ledger(tmp_path, _ledger())
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    with pytest.raises(SystemExit) as exc:
        main(["chip-report", "--season", _SEASON, "--models", "m", "--control", "x"])
    assert exc.value.code == 2
    assert "control arm 'x' missing" in capsys.readouterr().err


def test_capture_table_is_built_and_rendered() -> None:
    """GW2-4 do not span the 2025-26 first window, so nothing is held."""
    report = build_chip_report(_ledger(), ["m"], _rules())
    ChipCaptureSchema.validate(report.capture)
    assert report.capture.height == 4
    assert not report.capture["held"].any()
    assert report.capture["capture"].null_count() == 4
    rb = report.capture.filter(
        (pl.col("model_id") == _RB) & (pl.col("chip") == "3xc")
    ).row(0, named=True)
    assert (rb["played_gw"], rb["gain_at_played"], rb["best_gain"]) == (4, 5, 5)
    md = format_chip_report(report)
    assert "## Chip capture (gain when played / best gain in window)" in md
    assert f"| {_RB} | 3xc | first | False | 4 | 5 | 4 | 5 |  |" in md


def test_capture_cells_are_formatted_to_two_decimals() -> None:
    weeks = [_week("m", gw) for gw in range(1, 20)]
    arm = [
        _week("m::chip_rule_based", gw, captain_pts=6 if gw == 3 else 2)
        for gw in range(1, 20)
    ]
    arm[1] = _week("m::chip_rule_based", 2, chip="3xc")
    report = build_chip_report(pl.concat(weeks + arm), ["m"], _rules())
    md = format_chip_report(report)
    assert f"| {_RB} | 3xc | first | True | 2 | 2 | 3 | 6 | 0.33 |" in md
    assert "| m | bboost | first | True |  |  | 2 | 0 |  |" in md


def test_default_report_markdown_is_pinned(tmp_path: Path) -> None:
    """Without ``--free-hit-capture`` the report is byte-identical to before it.

    The hash is ``chip_report.md`` for ``_ledger()`` as written before the
    Free Hit capture option existed.
    """
    _write_ledger(tmp_path, _ledger())
    report = run_chip_report(tmp_path, ["m"], _SEASON)
    assert report.free_hit is None
    md = write_chip_report(report, tmp_path / "out").read_bytes()
    assert hashlib.sha256(md).hexdigest() == (
        "608670c997bc57cea483ea9a3d8094515944859f9118443037c37b909f549089"
    )
    assert not (tmp_path / "out" / "free_hit_capture.parquet").exists()

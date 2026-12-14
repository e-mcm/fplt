"""This-GW leaders prefixed to the recommendation ntfy."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from fplt.auth import AuthCheckResult
from fplt.automation.ops_tick import compose_recommendation
from fplt.automation.recommendation_digest import (
    RecommendationDigestError,
    attach_recommendation_digest,
    build_recommendation_digest,
    format_recommendation_digest,
)
from fplt.schemas.manifests import AsOfDeadline
from fplt.store.runs import RunWriter
from fplt.types import GWKey

_SEASON = "2026-27"
_GW = 16
_SPEC = "dc_layered_v4_native"
_DEADLINE = datetime(2026, 12, 12, 11, 0, tzinfo=UTC)


def _players(*rows: tuple[int, str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": [key for key, _, _ in rows],
            "web_name": [name for _, name, _ in rows],
            "position": [pos for _, _, pos in rows],
        },
        schema={
            "player_key": pl.Int64,
            "web_name": pl.Utf8,
            "position": pl.Utf8,
        },
    )


def _predictions(
    rows: list[tuple[int, int, float, float | None]], *, gw: int = _GW
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": [key for key, _, _, _ in rows],
            "fixture_id": [fixture for _, fixture, _, _ in rows],
            "target_season": [_SEASON] * len(rows),
            "target_gw": [gw] * len(rows),
            "xpts": [xpts for _, _, xpts, _ in rows],
            "p_haul": [haul for _, _, _, haul in rows],
        },
        schema={
            "player_key": pl.Int64,
            "fixture_id": pl.Int64,
            "target_season": pl.Utf8,
            "target_gw": pl.Int64,
            "xpts": pl.Float64,
            "p_haul": pl.Float64,
        },
    )


def _teams(*pairs: tuple[int, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "team_key": [key for key, _ in pairs],
            "short_name": [name for _, name in pairs],
        },
        schema={"team_key": pl.Int64, "short_name": pl.Utf8},
    )


def _score_row(
    fixture: int,
    team: int,
    opp: int,
    *,
    home: bool,
    team_eg: float,
    opp_eg: float,
    p_cs: float,
    gw: int = _GW,
) -> dict[str, object]:
    return {
        "fixture_id": fixture,
        "target_season": _SEASON,
        "target_gw": gw,
        "team_key": team,
        "opponent_team_key": opp,
        "is_home": home,
        "team_eg": team_eg,
        "opp_eg": opp_eg,
        "p_cs": p_cs,
    }


def _render(
    predictions: pl.DataFrame,
    players: pl.DataFrame,
    teams: pl.DataFrame | None = None,
    scoreline: pl.DataFrame | None = None,
    *,
    n: int = 5,
) -> str:
    return format_recommendation_digest(
        predictions,
        players,
        teams if teams is not None else _teams(),
        scoreline,
        season=_SEASON,
        gw=_GW,
        spec_label=_SPEC,
        n=n,
    )


def test_ranks_xpts_and_haul_per_position_and_cuts_at_five() -> None:
    """DGW xPts sum and mean haul; the sixth GK drops; haul order differs."""
    keepers = [(index, f"K{index}", "GK") for index in range(1, 7)]
    players = _players(
        *keepers,
        (10, "TieLow", "DEF"),
        (20, "TieHigh", "DEF"),
        (100, "Palmer", "MID"),
        (101, "Gordon", "MID"),
        (200, "Haaland", "FWD"),
        (201, "Watkins", "FWD"),
    )
    rows: list[tuple[int, int, float, float | None]] = [
        *((index, index, float(7 - index), 0.01 * index) for index in range(1, 7)),
        (10, 10, 4.0, 0.2),
        (20, 20, 4.0, 0.2),
        (100, 1, 3.0, 0.2),
        (100, 2, 4.0, 0.4),
        (101, 3, 6.5, 0.1),
        (200, 4, 9.0, 0.1),
        (201, 5, 4.0, 0.4),
        # Later horizon must not enter this week's list.
        (200, 9, 40.0, 0.9),
    ]
    # The horizon row is rewritten below with target_gw 17.
    predictions = _predictions(rows[:-1])
    later = _predictions([rows[-1]], gw=17)
    text = _render(pl.concat([predictions, later], how="vertical"), players)
    assert text.startswith(f"GW{_GW} · {_SPEC}\n")
    xpts, _, haul = text.partition("P(haul)")
    assert "K1 6.0, K2 5.0, K3 4.0, K4 3.0, K5 2.0" in xpts
    assert "K6" not in xpts
    # Equal xPts: lower player_key first.
    assert "TieLow 4.0, TieHigh 4.0" in xpts
    # 3 + 4 across the double, ahead of the single 6.5.
    assert "Palmer 7.0, Gordon 6.5" in xpts
    assert "Haaland 9.0, Watkins 4.0" in xpts
    assert "Haaland 40.0" not in text
    assert "Watkins 40%, Haaland 10%" in haul
    assert "Palmer 30%, Gordon 10%" in haul


def test_null_haul_is_called_out_and_partial_haul_raises() -> None:
    players = _players((1, "Raya", "GK"))
    text = _render(_predictions([(1, 1, 4.0, None)]), players)
    assert "P(haul)\nnot on this predict run" in text
    with pytest.raises(RecommendationDigestError, match="partly null"):
        _render(
            _predictions([(1, 1, 2.0, 0.2), (1, 2, 2.0, None)]),
            players,
        )


def test_missing_label_empty_name_and_bad_position_raise() -> None:
    predictions = _predictions([(1, 1, 4.0, 0.2)])
    with pytest.raises(RecommendationDigestError, match="no player label"):
        _render(predictions, _players())
    with pytest.raises(RecommendationDigestError, match="empty web_name"):
        _render(predictions, _players((1, "", "GK")))
    with pytest.raises(RecommendationDigestError, match="position not in"):
        _render(predictions, _players((1, "Raya", "AM")))


def test_null_xpts_and_bad_n_raise() -> None:
    players = _players((1, "Raya", "GK"))
    frame = _predictions([(1, 1, 4.0, 0.2)]).with_columns(pl.lit(None).alias("xpts"))
    with pytest.raises(RecommendationDigestError, match="null xpts"):
        _render(frame, players)
    with pytest.raises(ValueError, match="n must be positive"):
        _render(_predictions([(1, 1, 4.0, 0.2)]), players, n=0)


def test_duplicate_fixture_row_keeps_the_last_xpts() -> None:
    text = _render(
        _predictions([(1, 1, 1.0, 0.1), (1, 1, 9.0, 0.2)]),
        _players((1, "Raya", "GK")),
    )
    assert "Raya 9.0" in text
    assert "Raya 1.0" not in text


def test_fixture_lists_rank_gap_and_clean_sheet_separately() -> None:
    gaps = [2.8, 1.5, 0.8, 0.6, 0.4, 0.1]
    home_cs = [0.70, 0.55, 0.40, 0.25, 0.15, 0.90]
    rows: list[dict[str, object]] = []
    names: list[tuple[int, str]] = []
    for index, gap in enumerate(gaps, start=1):
        home_key = index * 2 - 1
        away_key = index * 2
        names.extend([(home_key, f"H{index}"), (away_key, f"A{index}")])
        home_eg = gap
        rows.append(
            _score_row(
                index,
                home_key,
                away_key,
                home=True,
                team_eg=home_eg,
                opp_eg=0.0,
                p_cs=home_cs[index - 1],
            )
        )
        rows.append(
            _score_row(
                index,
                away_key,
                home_key,
                home=False,
                team_eg=0.0,
                opp_eg=home_eg,
                p_cs=0.80 if index == 2 else 0.05,
            )
        )
    text = _render(
        _predictions([(1, 1, 1.0, 0.1)]),
        _players((1, "Raya", "GK")),
        _teams(*names),
        pl.DataFrame(rows),
    )
    gap_block, _, cs_block = text.partition("Clean sheet")
    assert "1. H1 (H) 2.8–0.0 A1  Δ2.8" in gap_block
    assert "5. H5 (H) 0.4–0.0 A5  Δ0.4" in gap_block
    assert "H6" not in gap_block.split("Clean sheet")[0]
    assert "Δ0.1" not in gap_block
    # Highest clean-sheet side is the small-gap home team, not the biggest gap.
    assert cs_block.startswith("\n1. H6 vs A6 (H) 90%")
    assert "2. A2 vs H2 (A) 80%" in cs_block
    assert "H1 vs A1 (H) 70%" in cs_block


def test_scoreline_problems_are_named() -> None:
    players = _players((1, "Raya", "GK"))
    predictions = _predictions([(1, 1, 1.0, 0.1)])
    assert "no scoreline component" in _render(predictions, players, scoreline=None)
    later = pl.DataFrame(
        [
            _score_row(1, 1, 2, home=True, team_eg=1.0, opp_eg=0.2, p_cs=0.3, gw=17),
            _score_row(1, 2, 1, home=False, team_eg=0.2, opp_eg=1.0, p_cs=0.1, gw=17),
        ]
    )
    assert "no fixtures this gameweek" in _render(
        predictions, players, _teams((1, "ARS"), (2, "WOL")), later
    )
    away_only = pl.DataFrame(
        [_score_row(1, 2, 1, home=False, team_eg=0.2, opp_eg=1.0, p_cs=0.1)]
    )
    with pytest.raises(RecommendationDigestError, match="exactly one home"):
        _render(predictions, players, _teams((1, "ARS"), (2, "WOL")), away_only)
    two_home = pl.DataFrame(
        [
            _score_row(1, 1, 2, home=True, team_eg=1.0, opp_eg=0.2, p_cs=0.3),
            _score_row(1, 1, 2, home=True, team_eg=1.0, opp_eg=0.2, p_cs=0.3),
        ]
    )
    with pytest.raises(RecommendationDigestError, match="exactly one home"):
        _render(predictions, players, _teams((1, "ARS"), (2, "WOL")), two_home)
    with pytest.raises(RecommendationDigestError, match="no short_name"):
        _render(
            predictions,
            players,
            _teams((1, "ARS")),
            pl.DataFrame(
                [
                    _score_row(1, 1, 2, home=True, team_eg=1.0, opp_eg=0.2, p_cs=0.3),
                    _score_row(1, 2, 1, home=False, team_eg=0.2, opp_eg=1.0, p_cs=0.1),
                ]
            ),
        )
    blank_name = pl.DataFrame(
        [
            _score_row(1, 1, 2, home=True, team_eg=1.0, opp_eg=0.2, p_cs=0.3),
            _score_row(1, 2, 1, home=False, team_eg=0.2, opp_eg=1.0, p_cs=0.1),
        ]
    )
    with pytest.raises(RecommendationDigestError, match="empty short_name"):
        _render(predictions, players, _teams((1, ""), (2, "WOL")), blank_name)
    null_cs = blank_name.with_columns(pl.lit(None).cast(pl.Float64).alias("p_cs"))
    with pytest.raises(RecommendationDigestError, match="null"):
        _render(predictions, players, _teams((1, "ARS"), (2, "WOL")), null_cs)


def test_empty_predictions_still_lists_fixtures() -> None:
    scoreline = pl.DataFrame(
        [
            _score_row(1, 1, 2, home=True, team_eg=1.5, opp_eg=0.4, p_cs=0.42),
            _score_row(1, 2, 1, home=False, team_eg=0.4, opp_eg=1.5, p_cs=0.11),
        ]
    )
    text = _render(
        _predictions([]),
        _players(),
        _teams((1, "ARS"), (2, "WOL")),
        scoreline,
    )
    assert "No player predictions for this gameweek." in text
    assert "1. ARS (H) 1.5–0.4 WOL  Δ1.1" in text
    assert "ARS vs WOL (H) 42%" in text


def test_attach_omits_digest_when_nothing_was_predicted(tmp_path: Path) -> None:
    text = attach_recommendation_digest(
        tmp_path,
        GWKey(_SEASON, _GW),
        "# plan\n",
        spec_label=_SPEC,
    )
    assert text == "# plan\n"
    assert (
        attach_recommendation_digest(
            tmp_path, GWKey(_SEASON, _GW), "   ", spec_label=_SPEC
        )
        == ""
    )


def test_build_uses_newest_predict_and_deadline_labels(tmp_path: Path) -> None:
    _write_labels(tmp_path)
    _write_predict(tmp_path, "2026-01-01", xpts=99.0, with_scoreline=False)
    _write_predict(tmp_path, "2026-01-02", xpts=3.2, with_scoreline=True)
    _write_predict(
        tmp_path,
        "2026-01-03",
        xpts=50.0,
        with_scoreline=False,
        spec="other_spec",
    )
    text = build_recommendation_digest(tmp_path, GWKey(_SEASON, _GW), spec_label=_SPEC)
    assert "New 3.2" in text
    assert "99" not in text
    assert "50" not in text
    assert "Stale" not in text
    assert "Future" not in text
    assert "ARS (H) 1.8–0.6 WOL  Δ1.2" in text
    assert "ARS vs WOL (H) 48%" in text
    prefixed = attach_recommendation_digest(
        tmp_path, GWKey(_SEASON, _GW), "# plan", spec_label=_SPEC
    )
    assert prefixed.startswith("GW16 · ")
    assert prefixed.endswith("\n\n# plan\n")
    alone = attach_recommendation_digest(
        tmp_path, GWKey(_SEASON, _GW), "  ", spec_label=_SPEC
    )
    assert alone.startswith("GW16 · ")
    assert "# plan" not in alone


def test_build_names_missing_predict_pieces(tmp_path: Path) -> None:
    _write_predict(tmp_path, "2026-01-01", xpts=1.0, with_scoreline=False, gw=15)
    with pytest.raises(RecommendationDigestError, match="no predict run"):
        build_recommendation_digest(tmp_path, GWKey(_SEASON, _GW), spec_label=_SPEC)
    _write_predict(tmp_path, "2026-01-02", xpts=1.0, with_scoreline=False)
    parquet = (
        tmp_path / "runs" / "run=2026-01-02" / "predictions" / "player_fixture.parquet"
    )
    parquet.unlink()
    with pytest.raises(RecommendationDigestError, match="no player_fixture"):
        build_recommendation_digest(tmp_path, GWKey(_SEASON, _GW), spec_label=_SPEC)


def test_build_names_bad_staged_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_predict(tmp_path, "2026-01-02", xpts=1.0, with_scoreline=False)
    key = GWKey(_SEASON, _GW)
    with pytest.raises(RecommendationDigestError, match="staged players missing"):
        build_recommendation_digest(tmp_path, key, spec_label=_SPEC)
    path = tmp_path / "staged" / "players" / "part.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        {"season": [_SEASON], "player_key": [1], "available_at": [_DEADLINE]}
    ).write_parquet(path)
    with pytest.raises(RecommendationDigestError, match="missing"):
        build_recommendation_digest(tmp_path, key, spec_label=_SPEC)
    pl.DataFrame(
        {
            "season": ["2024-25"],
            "player_key": [1],
            "web_name": ["Old"],
            "position": ["GK"],
            "available_at": [_DEADLINE],
        }
    ).write_parquet(path)
    with pytest.raises(RecommendationDigestError, match="no players rows"):
        build_recommendation_digest(tmp_path, key, spec_label=_SPEC)

    def _bad_deadline(_data_dir: Path) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "run_type": ["predict"],
                "spec_label": [_SPEC],
                "as_of_season": [_SEASON],
                "as_of_gw": [_GW],
                "run_id": ["2026-01-02"],
                "deadline_utc": ["not-a-time"],
            }
        )

    monkeypatch.setattr(
        "fplt.automation.recommendation_digest.scan_succeeded_runs",
        _bad_deadline,
    )
    with pytest.raises(RecommendationDigestError, match="deadline_utc"):
        build_recommendation_digest(tmp_path, key, spec_label=_SPEC)


def test_format_rejects_broken_frames() -> None:
    predictions = _predictions([(1, 1, 4.0, 0.2)])
    with pytest.raises(RecommendationDigestError, match="predictions is missing"):
        format_recommendation_digest(
            predictions.drop("xpts"),
            _players((1, "Raya", "GK")),
            _teams(),
            None,
            season=_SEASON,
            gw=_GW,
            spec_label=_SPEC,
        )
    with pytest.raises(RecommendationDigestError, match="players is missing"):
        format_recommendation_digest(
            predictions,
            pl.DataFrame({"web_name": ["Raya"]}),
            _teams(),
            None,
            season=_SEASON,
            gw=_GW,
            spec_label=_SPEC,
        )
    with pytest.raises(RecommendationDigestError, match="duplicate player_key"):
        _render(predictions, _players((1, "Raya", "GK"), (1, "Other", "GK")))


def test_compose_without_auth_keeps_the_digest_newline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bare(*_args: object, **_kwargs: object) -> str:
        return "DIGEST"

    monkeypatch.setattr(
        "fplt.automation.ops_tick.attach_recommendation_digest",
        _bare,
    )
    text = compose_recommendation(
        tmp_path,
        GWKey(_SEASON, _GW),
        "# plan",
        None,
        spec_label=_SPEC,
    )
    assert text == "DIGEST\n"


def test_compose_keeps_the_manual_apply_banner_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fake_digest(*_args: object, **_kwargs: object) -> str:
        return "DIGEST\n\n# plan\n"

    monkeypatch.setattr(
        "fplt.automation.ops_tick.attach_recommendation_digest",
        _fake_digest,
    )
    auth = AuthCheckResult(
        level="urgent",
        reason="expired",
        message="token expired",
        manual_apply=True,
    )
    text = compose_recommendation(
        tmp_path,
        GWKey(_SEASON, _GW),
        "# plan\n",
        auth,
        spec_label=_SPEC,
    )
    assert text.startswith("*** apply manually: token expired ***")
    assert "DIGEST" in text
    assert text.index("apply manually") < text.index("DIGEST")


def _write_labels(root: Path) -> None:
    earlier = _DEADLINE - timedelta(days=1)
    later = _DEADLINE + timedelta(days=1)
    players = pl.DataFrame(
        {
            "season": [_SEASON, _SEASON, _SEASON],
            "player_key": [1, 1, 1],
            "web_name": ["Stale", "New", "Future"],
            "position": ["GK", "GK", "GK"],
            "team_key": [1, 1, 1],
            "available_at": [earlier, _DEADLINE, later],
        }
    )
    teams = pl.DataFrame(
        {
            "season": [_SEASON, _SEASON],
            "team_key": [1, 2],
            "short_name": ["ARS", "WOL"],
            "available_at": [_DEADLINE, _DEADLINE],
        }
    )
    for name, frame in (("players", players), ("teams", teams)):
        path = root / "staged" / name / "part.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)


def _write_predict(
    root: Path,
    run_id: str,
    *,
    xpts: float,
    with_scoreline: bool,
    spec: str = _SPEC,
    gw: int = _GW,
) -> None:
    deadline = AsOfDeadline(season=_SEASON, gw=gw, deadline_utc=_DEADLINE)
    predictions = _predictions([(1, 1, xpts, 0.2)], gw=gw)
    with RunWriter(
        root,
        kind="official",
        mode="live",
        run_type="predict",
        spec_hash="a" * 64,
        spec_label=spec,
        model_id="m1",
        as_of=[deadline],
        horizon=3,
        code_sha="abc1234",
        lockfile_hash="b" * 64,
        host="test",
        started_at=_DEADLINE,
        run_id=run_id,
        build_id="build",
        auto_build_id=False,
    ) as writer:
        writer.write_parquet("predictions/player_fixture.parquet", predictions)
        if with_scoreline:
            writer.write_parquet(
                "predictions/components/scoreline.parquet",
                pl.DataFrame(
                    [
                        _score_row(
                            1, 1, 2, home=True, team_eg=1.8, opp_eg=0.6, p_cs=0.48
                        ),
                        _score_row(
                            1, 2, 1, home=False, team_eg=0.6, opp_eg=1.8, p_cs=0.12
                        ),
                    ]
                ),
            )

"""Promoted-team diagnostic recovers a known synthetic rating bias (#593)."""

from pathlib import Path

import polars as pl
import pytest

from fplt.backtest.dc_promoted import (
    DEFAULT_SPEC,
    _bias,
    format_promoted_diagnostic,
    run_promoted_diagnostic,
    write_promoted_diagnostic,
)
from fplt.cli import main
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec, load_model_specs
from tests.builders import build_promoted_league

_SEASON = "2024-25"
_PROMOTED = 11


def _league(tmp_path: Path, **kwargs: object) -> DataStore:
    return build_promoted_league(DataStore(tmp_path), **kwargs)  # type: ignore[arg-type]


def _row(frame: pl.DataFrame, cohort: str, season: str = _SEASON) -> dict[str, float]:
    return frame.filter(
        (pl.col("cohort") == cohort) & (pl.col("season") == season)
    ).row(0, named=True)


def test_recovers_known_promoted_bias(tmp_path: Path) -> None:
    store = _league(
        tmp_path, promoted_attack=0.3, promoted_defence=2.2, played_weeks=18
    )
    result = run_promoted_diagnostic(store, [_SEASON], first_n=18)
    promoted = _row(result.bias, "promoted")
    other = _row(result.bias, "non_promoted")
    assert promoted["n"] == 18
    # The model gives the weak promoted side too much attack and too little
    # leakiness: λ for is well above realised, λ against well below.
    assert promoted["ratio_for"] > 1.5
    assert promoted["bias_for"] > 0.3
    assert promoted["ratio_against"] < 0.9
    assert promoted["bias_against"] < -0.2
    assert 0.8 < other["ratio_for"] < 1.2
    assert result.bias.filter(pl.col("season") == "all").height == 2


def test_counts_show_weighted_below_raw_and_promoted_start(tmp_path: Path) -> None:
    result = run_promoted_diagnostic(_league(tmp_path), [_SEASON], first_n=4)
    counts = result.counts
    first = counts.filter((pl.col("gw") == 1) & (pl.col("team_key") == _PROMOTED)).row(
        0, named=True
    )
    assert first["promoted"] is True
    assert first["n_matches"] == 0.0
    assert first["n_effective"] == 0.0
    assert first["shrink_raw"] == pytest.approx(1.0)
    established = counts.filter((pl.col("gw") == 4) & ~pl.col("promoted"))
    assert (established["n_effective"] < established["n_matches"]).all()
    assert (established["shrink_eff"] > established["shrink_raw"]).all()
    third = counts.filter((pl.col("gw") == 4) & (pl.col("team_key") == _PROMOTED))
    assert third["n_matches"][0] == 3.0
    assert result.metrics.filter(pl.col("cohort") == "promoted_involved").height == 6


def test_no_earlier_season_flags_nobody(tmp_path: Path) -> None:
    result = run_promoted_diagnostic(_league(tmp_path), ["2023-24"], first_n=3)
    assert not result.sides["promoted"].any()
    assert result.bias["cohort"].unique().to_list() == ["non_promoted"]
    assert result.metrics["cohort"].unique().to_list() == ["other"]


def test_team_with_blank_early_gameweeks_counts_from_first_match(
    tmp_path: Path,
) -> None:
    store = _league(tmp_path, blank_weeks=3)
    result = run_promoted_diagnostic(store, [_SEASON], first_n=6)
    mine = result.sides.filter(pl.col("team_key") == _PROMOTED).sort("gw")
    assert mine["gw"].min() == 4
    assert mine["match_no"].to_list()[:2] == [1, 2]
    assert mine["promoted"].all()


def test_gameweeks_without_results_are_skipped(tmp_path: Path) -> None:
    result = run_promoted_diagnostic(
        _league(tmp_path, played_weeks=3), [_SEASON], first_n=6
    )
    assert result.sides["gw"].max() == 3
    assert result.counts["gw"].max() == 6


def test_season_without_results_gives_empty_validated_frames(tmp_path: Path) -> None:
    result = run_promoted_diagnostic(
        _league(tmp_path, played_weeks=0), [_SEASON], first_n=2
    )
    assert result.sides.is_empty()
    assert result.bias.is_empty()
    assert result.metrics.is_empty()
    assert format_promoted_diagnostic(result) == "(no finished fixtures in the window)"


def test_predictions_ignore_results_after_the_deadline(tmp_path: Path) -> None:
    store = _league(tmp_path)
    base = run_promoted_diagnostic(store, [_SEASON], first_n=6)
    fixtures = store.read("fixtures")
    late = fixtures.filter(
        (pl.col("season") == _SEASON) & (pl.col("gw") >= 6) & pl.col("finished")
    ).with_columns(pl.lit(9).alias("team_h_score"), pl.lit(0).alias("team_a_score"))
    store.write("fixtures", late)
    changed = run_promoted_diagnostic(store, [_SEASON], first_n=6)
    keys = ["gw", "fixture_id", "team_key"]
    left = base.sides.filter(pl.col("gw") <= 6).sort(keys)
    right = changed.sides.filter(pl.col("gw") <= 6).sort(keys)
    assert left.height == right.height
    assert left["lambda_for"].to_list() == pytest.approx(
        right["lambda_for"].to_list(), rel=1e-5
    )


def test_results_do_not_depend_on_fixture_ids_repeating(tmp_path: Path) -> None:
    """Fixture ids restart per season; a join keyed without season would differ."""
    seasons = ["2023-24", _SEASON]
    repeated = run_promoted_diagnostic(_league(tmp_path / "a"), seasons, first_n=6)
    unique = run_promoted_diagnostic(
        _league(tmp_path / "b", fixture_ids_per_season=False), seasons, first_n=6
    )
    keys = ["season", "gw", "team_key"]
    left = repeated.sides.drop("fixture_id").sort(keys)
    right = unique.sides.drop("fixture_id").sort(keys)
    assert left.height == right.height > 0
    assert left["lambda_for"].to_list() == pytest.approx(
        right["lambda_for"].to_list(), rel=1e-9
    )
    assert left["goals_for"].to_list() == right["goals_for"].to_list()


def test_zero_priors_leave_shrink_undefined_for_unseen_teams(tmp_path: Path) -> None:
    spec = ModelSpec(
        name="dc_noprior",
        kind="dixon_coles",
        params={"xi": 0.0065, "home_advantage": 1.3, "rho": -0.1},
    )
    result = run_promoted_diagnostic(_league(tmp_path), [_SEASON], spec=spec, first_n=2)
    first = result.counts.filter(
        (pl.col("gw") == 1) & (pl.col("team_key") == _PROMOTED)
    ).row(0, named=True)
    assert first["shrink_raw"] is None
    assert first["shrink_eff"] is None


def test_ratio_is_null_when_no_goals() -> None:
    sides = pl.DataFrame(
        {
            "season": ["s"],
            "gw": [1],
            "fixture_id": [1],
            "team_key": [1],
            "is_home": [True],
            "promoted": [True],
            "match_no": [1],
            "lambda_for": [1.0],
            "lambda_against": [1.0],
            "goals_for": [0.0],
            "goals_against": [0.0],
        }
    )
    row = _row(_bias(sides), "promoted", "s")
    assert row["ratio_for"] is None
    assert row["ratio_against"] is None
    assert row["bias_for"] == pytest.approx(1.0)


def test_unknown_season_raises_key_error(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="2030-31"):
        run_promoted_diagnostic(_league(tmp_path), ["2030-31"], first_n=1)


def test_rejects_bad_arguments(tmp_path: Path) -> None:
    store = _league(tmp_path)
    with pytest.raises(ValueError, match="first_n"):
        run_promoted_diagnostic(store, [_SEASON], first_n=0)
    spec = load_model_specs()["poisson_score_v1"].model_copy(
        update={"kind": "odds_poisson"}
    )
    with pytest.raises(ValueError, match="dixon_coles"):
        run_promoted_diagnostic(store, [_SEASON], spec=spec)


def test_write_and_format(tmp_path: Path) -> None:
    result = run_promoted_diagnostic(_league(tmp_path / "d"), [_SEASON], first_n=2)
    out = tmp_path / "out"
    write_promoted_diagnostic(result, out)
    for name in ("sides", "bias", "metrics", "counts"):
        assert pl.read_parquet(out / f"{name}.parquet").height > 0
    assert "promoted" in format_promoted_diagnostic(result)


def test_cli_runs_and_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _league(tmp_path / "data")
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "out"
    main(
        [
            "dc-promoted-diagnostic",
            "--seasons",
            _SEASON,
            "--first-n",
            "2",
            "--spec",
            DEFAULT_SPEC,
            "--output-dir",
            str(out),
        ]
    )
    assert "promoted" in capsys.readouterr().out
    assert (out / "bias.parquet").is_file()


def test_cli_unknown_spec_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        main(["dc-promoted-diagnostic", "--seasons", _SEASON, "--spec", "nope"])
    assert exc.value.code == 2

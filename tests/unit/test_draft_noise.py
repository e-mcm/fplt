"""Seeded noisy initial draft (``fplt.optimise.draft_noise``)."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from fplt.backtest.simulated_season import (
    DecisionPolicy,
    run_chip_arm_sim_season,
    run_simulated_season_eval,
)
from fplt.cli import main
from fplt.optimise import decisions as decisions_mod
from fplt.optimise.chip_windows import chip_arm_model_id, parse_chip_arm_model_id
from fplt.optimise.decisions import (
    read_decisions,
    run_chip_decision_board,
    run_decision_bakeoff,
    run_decisions,
    simulate_decisions,
)
from fplt.optimise.draft_noise import (
    DraftNoise,
    DraftNoiseError,
    draft_noise_factors,
    load_draft_noise_config,
    perturb_draft_points,
    replay_base_model_id,
    require_seeded_draft_start,
    resolve_draft_noise,
    restore_draft_forecasts,
)
from fplt.optimise.plan import GameweekPlan
from fplt.optimise.state import OwnedPlayer, load_squad_state
from fplt.settings import get_settings
from tests.builders import (
    CHIP_WORLD_SEASON,
    stage_chip_world,
    write_chip_world_predictions,
)

_MODEL = "rolling_mean_v1"
_REPO = Path(__file__).resolve().parents[2]
_SCALE = load_draft_noise_config().scale
# Chips-off decisions on the chip world (GW1-9, H=2) before draft seeds
# existed: without a seed the replay must stay byte-identical.
_UNSEEDED_DIGEST = "79dd9659d64ef7fb439df56fce380ae915b121c93a03cec3513549e777f153a4"


def _base_id() -> str:
    return decisions_mod.load_model_specs()[_MODEL].model_id


def _world(root: Path) -> Path:
    stage_chip_world(root)
    write_chip_world_predictions(root, _MODEL)
    return root


def _gw1_squad(frame: pl.DataFrame, model_id: str) -> list[int]:
    return sorted(
        frame.filter((pl.col("model_id") == model_id) & (pl.col("gw") == 1))[
            "player_key"
        ].to_list()
    )


# --- noise -----------------------------------------------------------------


@given(
    seed=st.integers(min_value=0, max_value=2**31),
    season=st.sampled_from(["2024-25", "2025-26"]),
    keys=st.lists(
        st.integers(min_value=1, max_value=10**6), min_size=1, max_size=20, unique=True
    ),
    scale=st.floats(min_value=1e-3, max_value=2.0),
)
def test_factors_are_positive_and_keyed_by_seed_season_player(
    seed: int, season: str, keys: list[int], scale: float
) -> None:
    factors = draft_noise_factors(keys, seed=seed, season=season, scale=scale)
    assert set(factors) == set(keys)
    assert all(math.isfinite(f) and f > 0.0 for f in factors.values())
    # Same (seed, season, player) → same factor, whatever else is drawn.
    alone = draft_noise_factors(keys[:1], seed=seed, season=season, scale=scale)
    reversed_ = draft_noise_factors(keys[::-1], seed=seed, season=season, scale=scale)
    assert alone[keys[0]] == factors[keys[0]]
    assert reversed_ == factors
    # The log factor is scale * z - scale^2 / 2 with z shared across scales.
    doubled = draft_noise_factors(keys, seed=seed, season=season, scale=2 * scale)
    for key in keys:
        z = (math.log(factors[key]) + scale * scale / 2) / scale
        z2 = (math.log(doubled[key]) + 2 * scale * scale) / (2 * scale)
        assert z == pytest.approx(z2, abs=1e-6)


@given(seed=st.integers(min_value=0, max_value=1000))
def test_factors_differ_across_seeds_and_seasons(seed: int) -> None:
    keys = list(range(1, 6))
    one = draft_noise_factors(keys, seed=seed, season="2025-26", scale=0.3)
    assert one != draft_noise_factors(keys, seed=seed + 1, season="2025-26", scale=0.3)
    assert one != draft_noise_factors(keys, seed=seed, season="2024-25", scale=0.3)


def test_factors_are_mean_preserving() -> None:
    """E[factor] = 1: the sample mean over 20k players is within 4 SE of 1."""
    n = 20_000
    factors = list(
        draft_noise_factors(range(n), seed=7, season="2025-26", scale=_SCALE).values()
    )
    mean = sum(factors) / n
    sd = math.sqrt(sum((f - mean) ** 2 for f in factors) / (n - 1))
    assert abs(mean - 1.0) < 4 * sd / math.sqrt(n)
    # And the spread is the configured lognormal one.
    expected_sd = math.sqrt(math.exp(_SCALE**2) - 1.0)
    assert sd == pytest.approx(expected_sd, rel=0.05)


@pytest.mark.parametrize("scale", [0.0, -0.1, math.nan, math.inf])
def test_factors_refuse_bad_scale(scale: float) -> None:
    with pytest.raises(DraftNoiseError, match="positive number"):
        draft_noise_factors([1], seed=1, season="2025-26", scale=scale)


def test_factors_refuse_negative_seed() -> None:
    with pytest.raises(DraftNoiseError, match="draft_seed must be >= 0"):
        draft_noise_factors([1], seed=-1, season="2025-26", scale=0.3)


def test_perturb_scales_xpts_and_sd_per_player() -> None:
    points = pl.DataFrame(
        {
            "player_key": [1, 1, 2],
            "step": [0, 1, 0],
            "xpts": [2.0, 4.0, 0.0],
            "xpts_sd": [1.0, 1.0, 1.0],
        }
    )
    noise = DraftNoise(seed=3, scale=0.5, label="draft_seed_3_noise_0.5")
    out = perturb_draft_points(points, noise, season="2025-26")
    factor = draft_noise_factors([1, 2], seed=3, season="2025-26", scale=0.5)
    assert out.columns == points.columns
    assert out["xpts"].to_list() == pytest.approx([2 * factor[1], 4 * factor[1], 0.0])
    assert out["xpts_sd"].to_list() == pytest.approx([factor[1], factor[1], factor[2]])
    empty = points.clear().drop("xpts_sd")
    assert perturb_draft_points(empty, noise, season="2025-26").is_empty()


# --- config and identity ----------------------------------------------------


def test_config_default_is_positive_and_overridable(tmp_path: Path) -> None:
    assert _SCALE > 0.0
    path = tmp_path / "noise.yaml"
    path.write_text("scale: 0.5\n", encoding="utf-8")
    assert load_draft_noise_config(path).scale == 0.5
    path.write_text("- 0.5\n", encoding="utf-8")
    with pytest.raises(DraftNoiseError, match="must contain a mapping"):
        load_draft_noise_config(path)
    path.write_text("scale: -0.5\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_draft_noise_config(path)


def test_resolve_labels_seed_and_non_default_noise() -> None:
    assert resolve_draft_noise(None) is None
    assert resolve_draft_noise(7) == DraftNoise(7, _SCALE, "draft_seed_7")
    assert resolve_draft_noise(7, _SCALE) == DraftNoise(7, _SCALE, "draft_seed_7")
    assert resolve_draft_noise(0, 0.5) == DraftNoise(0, 0.5, "draft_seed_0_noise_0.5")


@pytest.mark.parametrize(
    ("seed", "noise", "message"),
    [
        (None, 0.3, "draft_noise needs draft_seed"),
        (-1, None, "draft_seed must be >= 0"),
        (1, -0.2, "positive number"),
        (1, 0.0, "positive number"),
        (1, math.nan, "positive number"),
    ],
)
def test_resolve_refuses_bad_input(
    seed: int | None, noise: float | None, message: str
) -> None:
    with pytest.raises(DraftNoiseError, match=message):
        resolve_draft_noise(seed, noise)


def test_ledger_ids_compose_with_the_wildcard_pin() -> None:
    draft = resolve_draft_noise(7)
    assert replay_base_model_id("abc") == "abc"
    assert replay_base_model_id("abc", draft=draft) == "abc::draft_seed_7"
    both = replay_base_model_id("abc", pin_wildcard=[28, 8], draft=draft)
    assert both == "abc::wc_pin_8_28::draft_seed_7"
    arm = chip_arm_model_id(both, "optimised")
    assert arm == "abc::wc_pin_8_28::draft_seed_7::chip_optimised"
    assert parse_chip_arm_model_id(arm) == (both, "optimised")


@pytest.mark.parametrize(("gameweeks", "owned"), [([], 0), ([2, 3], 0), ([1, 2], 15)])
def test_require_seeded_draft_start(gameweeks: list[int], owned: int) -> None:
    with pytest.raises(DraftNoiseError, match="drafts at GW1 from an empty squad"):
        require_seeded_draft_start(gameweeks, owned=owned)
    require_seeded_draft_start([1, 2], owned=0)


# --- restore ----------------------------------------------------------------


def _draft_plan() -> GameweekPlan:
    positions = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
    xi = {1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15}
    picks = pl.DataFrame(
        {
            "step": [0] * 15,
            "player_key": list(range(1, 16)),
            "position": positions,
            "team_key": [k % 5 + 1 for k in range(1, 16)],
            "price": [50] * 15,
            "xpts": [9.0] * 15,
            "in_xi": [k in xi for k in range(1, 16)],
            "captain": [k == 1 for k in range(1, 16)],
            "vice": [k == 3 for k in range(1, 16)],
            "bought": [True] * 15,
            "sold": [False] * 15,
        }
    )
    return GameweekPlan(picks=picks, hits=(0.0,), free_transfers=(1,), points=99.0)


def test_restore_puts_real_forecasts_back_and_reopts_lineup() -> None:
    plan = _draft_plan()
    real = pl.DataFrame(
        {
            "player_key": list(range(1, 15)),
            "step": [0] * 14,
            "xpts": [float(k) for k in range(1, 15)],
        }
    )
    kept = restore_draft_forecasts(plan, real, lineup_reopt=False)
    picks = kept.picks.sort("player_key")
    # Player 15 has no forecast: zero, never the noisy value.
    assert picks["xpts"].to_list() == [float(k) for k in range(1, 15)] + [0.0]
    assert picks.select("in_xi", "captain", "vice").equals(
        plan.picks.sort("player_key").select("in_xi", "captain", "vice")
    )
    assert kept.hits == plan.hits
    assert kept.free_transfers == plan.free_transfers
    reopt = restore_draft_forecasts(plan, real, lineup_reopt=True).picks
    assert reopt.filter(pl.col("captain"))["player_key"].to_list() == [14]
    assert reopt.filter(pl.col("in_xi")).height == 11
    assert sorted(reopt["player_key"].to_list()) == list(range(1, 16))


# --- replays ----------------------------------------------------------------


def _legal(squad: pl.DataFrame, pool: pl.DataFrame) -> None:
    priced = squad.join(pool, on="player_key", how="inner", validate="1:1")
    assert priced.height == 15
    assert Counter(priced["position_right"].to_list()) == {
        "GK": 2,
        "DEF": 5,
        "MID": 5,
        "FWD": 3,
    }
    assert max(Counter(priced["team_key"].to_list()).values()) <= 3
    assert int(priced["price"].sum()) <= 1000


@pytest.mark.slow
@pytest.mark.timeout(240)
def test_seeded_board_pairs_arms_and_seeds_differ(tmp_path: Path) -> None:
    """Same seed → same legal draft for every arm; another seed → another."""
    root = _world(tmp_path)
    for seed in (0, 1):
        board = run_chip_decision_board(
            root,
            [_MODEL],
            CHIP_WORLD_SEASON,
            1,
            3,
            2,
            arms=["off", "optimised"],
            chip_rules_season="2025-26",
            pin_wildcard=[2],
            draft_seed=seed,
        )
        base = f"{_base_id()}::wc_pin_2::draft_seed_{seed}"
        assert set(board["base_model_id"].to_list()) == {base}
        assert set(board["model_name"].to_list()) == {_MODEL}
    ledger = read_decisions(root)
    squads = {
        seed: [
            _gw1_squad(ledger, model_id)
            for model_id in (
                f"{_base_id()}::wc_pin_2::draft_seed_{seed}",
                f"{_base_id()}::wc_pin_2::draft_seed_{seed}::chip_optimised",
            )
        ]
        for seed in (0, 1)
    }
    assert squads[0][0] == squads[0][1]
    assert squads[1][0] == squads[1][1]
    assert squads[0][0] != squads[1][0]
    pool = decisions_mod.candidates_as_of(
        decisions_mod.PITData(decisions_mod.DataStore(root)).view(
            decisions_mod.GWKey(CHIP_WORLD_SEASON, 1)
        )
    )
    for seed in (0, 1):
        _legal(
            ledger.filter(
                (pl.col("model_id") == f"{_base_id()}::wc_pin_2::draft_seed_{seed}")
                & (pl.col("gw") == 1)
            ).select("player_key", "position"),
            pool,
        )
    # The seeded draft week plays no chip; the pin still plays the Wildcard.
    optimised = ledger.filter(
        pl.col("model_id") == f"{_base_id()}::wc_pin_2::draft_seed_0::chip_optimised"
    )
    assert optimised.filter(pl.col("gw") == 1)["chip"].drop_nulls().is_empty()
    assert set(optimised.filter(pl.col("gw") == 2)["chip"].to_list()) == {"wildcard"}


@pytest.mark.slow
@pytest.mark.timeout(240)
def test_same_seed_repeats_and_later_weeks_see_real_forecasts(
    tmp_path: Path,
) -> None:
    root = _world(tmp_path)
    real_plan_squad = decisions_mod.plan_squad
    calls: list[tuple[pl.DataFrame, dict[str, object]]] = []

    def spy(pool: pl.DataFrame, points: pl.DataFrame, *args: object, **kwargs: object):
        calls.append((points, kwargs))
        return real_plan_squad(pool, points, *args, **kwargs)  # type: ignore[arg-type]

    with patch("fplt.optimise.decisions.plan_squad", side_effect=spy):
        run_decisions(
            root,
            _MODEL,
            CHIP_WORLD_SEASON,
            1,
            3,
            2,
            chip_arm="optimised",
            chip_rules_season="2025-26",
            draft_seed=5,
        )
    predictions = decisions_mod._prediction_rows(
        decisions_mod.read_predictions(root), _base_id(), CHIP_WORLD_SEASON
    )
    for gameweek, (points, kwargs) in zip((1, 2, 3), calls, strict=True):
        window = decisions_mod.horizon_gameweeks(gameweek, 2)
        real = decisions_mod._window_points(predictions, gameweek, window)
        same = points.sort("player_key", "step").equals(real.sort("player_key", "step"))
        # Only the draft is noisy and chips-off; later weeks are untouched.
        assert same == (gameweek != 1)
        assert (kwargs["chip_windows"] is None) == (gameweek == 1)
    first = read_decisions(root)
    model_id = f"{_base_id()}::draft_seed_5::chip_optimised"
    assert first["model_id"].unique().to_list() == [model_id]
    # Draft-week xpts in the ledger are the real forecasts.
    real_gw1 = dict(
        predictions.filter((pl.col("as_of_gw") == 1) & (pl.col("target_gw") == 1))
        .select("player_key", "xpts")
        .iter_rows()
    )
    for key, xpts in (
        first.filter(pl.col("gw") == 1).select("player_key", "xpts").iter_rows()
    ):
        assert xpts == pytest.approx(real_gw1[key])
    again = _world(tmp_path / "again")
    run_decisions(
        again,
        _MODEL,
        CHIP_WORLD_SEASON,
        1,
        3,
        2,
        chip_arm="optimised",
        chip_rules_season="2025-26",
        draft_seed=5,
    )
    assert (
        read_decisions(again)
        .sort("gw", "player_key")
        .equals(first.sort("gw", "player_key"))
    )


@pytest.mark.slow
@pytest.mark.timeout(240)
def test_no_seed_keeps_todays_replay(tmp_path: Path) -> None:
    """Without a seed the noise is never drawn and the ledger is unchanged."""
    root = _world(tmp_path)
    with patch(
        "fplt.optimise.decisions.perturb_draft_points", side_effect=AssertionError
    ):
        run_decisions(root, _MODEL, CHIP_WORLD_SEASON, 1, 9, 2)
    frame = read_decisions(root).sort("model_id", "gw", "player_key")
    assert frame["model_id"].unique().to_list() == [_base_id()]
    digest = hashlib.sha256(frame.write_csv().encode()).hexdigest()
    assert digest == _UNSEEDED_DIGEST


def test_bakeoff_reads_seeded_ids(tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> Path:
        seen.update(kwargs)
        return tmp_path

    rows = pl.DataFrame(
        {
            "model_id": [_base_id(), f"{_base_id()}::draft_seed_3"],
            "season": [CHIP_WORLD_SEASON] * 2,
            "gw": [1, 1],
        }
    )
    with (
        patch("fplt.optimise.decisions.run_decisions", side_effect=fake_run),
        patch("fplt.optimise.decisions.read_decisions", return_value=rows),
        patch(
            "fplt.optimise.decisions.summarise_decisions",
            side_effect=lambda frame: frame.select("model_id"),
        ),
    ):
        summary = run_decision_bakeoff(
            tmp_path, [_MODEL], CHIP_WORLD_SEASON, 1, 38, 1, draft_seed=3
        )
    assert seen == {"draft_seed": 3, "draft_noise": None}
    assert summary["model_id"].to_list() == [f"{_base_id()}::draft_seed_3"]
    assert summary["model_name"].to_list() == [_MODEL]


def test_runs_that_do_not_draft_at_gw1_are_refused(tmp_path: Path) -> None:
    root = _world(tmp_path)
    with (
        patch("fplt.optimise.decisions.plan_squad") as solve,
        pytest.raises(DraftNoiseError, match="got first gameweek 2"),
    ):
        run_decisions(root, _MODEL, CHIP_WORLD_SEASON, 2, 3, 1, draft_seed=1)
    with (
        patch("fplt.optimise.decisions.run_decisions") as run_mock,
        pytest.raises(DraftNoiseError, match="got first gameweek 2"),
    ):
        run_chip_decision_board(
            root, [_MODEL], CHIP_WORLD_SEASON, 2, 3, 1, draft_seed=1
        )
    run_mock.assert_not_called()
    owned = load_squad_state().model_copy(
        update={
            "owned": [OwnedPlayer(player_key=10, purchase_price=41, selling_price=41)]
        }
    )
    with pytest.raises(DraftNoiseError, match="with 1 owned players"):
        simulate_decisions(
            pl.DataFrame(),
            pl.DataFrame(),
            pl.DataFrame(),
            owned,
            model_id="m",
            season=CHIP_WORLD_SEASON,
            gameweeks=[1],
            horizon=1,
            draft_seed=1,
        )
    solve.assert_not_called()


def test_sim_season_tags_ids_and_forwards_the_seed(tmp_path: Path) -> None:
    root = _world(tmp_path)
    actuals = pl.DataFrame(
        {"gw": [1], "player_key": [10], "actual_pts": [2], "actual_minutes": [90]}
    )
    with pytest.raises(DraftNoiseError, match="got first gameweek 2"):
        run_chip_arm_sim_season(root, _MODEL, CHIP_WORLD_SEASON, 2, 9, 1, draft_seed=1)
    with (
        patch(
            "fplt.backtest.simulated_season.actual_rows_from_ledger",
            return_value=actuals,
        ),
        patch("fplt.backtest.simulated_season.run_simulated_season_eval") as eval_mock,
    ):
        run_chip_arm_sim_season(
            root,
            _MODEL,
            CHIP_WORLD_SEASON,
            1,
            9,
            1,
            arms=["off", "optimised"],
            chip_rules_season="2025-26",
            pin_wildcard=[5],
            draft_seed=4,
            draft_noise=0.5,
        )
    base = f"{_base_id()}::wc_pin_5::draft_seed_4_noise_0.5"
    policies = eval_mock.call_args.args[1]
    assert [p.policy_id for p in policies] == [base, f"{base}::chip_optimised"]
    assert eval_mock.call_args.kwargs["draft_seed"] == 4
    assert eval_mock.call_args.kwargs["draft_noise"] == 0.5


def test_sim_eval_gives_every_policy_the_seed() -> None:
    seen: dict[str, object] = {}

    def spy(*_args: object, **kwargs: object) -> pl.DataFrame:
        seen[str(kwargs["model_id"])] = (kwargs["draft_seed"], kwargs["draft_noise"])
        return pl.DataFrame()

    preds = pl.DataFrame(
        {"as_of_gw": [1], "target_gw": [1], "player_key": [1], "xpts": [1.0]}
    )
    with (
        patch("fplt.backtest.simulated_season.simulate_decisions", side_effect=spy),
        patch(
            "fplt.backtest.simulated_season.summarise_decisions",
            return_value=pl.DataFrame(),
        ),
    ):
        run_simulated_season_eval(
            pl.DataFrame(
                {
                    "gw": [1],
                    "player_key": [1],
                    "position": ["MID"],
                    "team_key": [1],
                    "price": [50],
                }
            ),
            [DecisionPolicy("a", preds), DecisionPolicy("b", preds)],
            load_squad_state().model_copy(update={"owned": [], "bank": 1000}),
            season="2025-26",
            gameweeks=[1],
            horizon=1,
            path_actuals=pl.DataFrame(
                {
                    "path_id": [0],
                    "gw": [1],
                    "player_key": [1],
                    "actual_pts": [2],
                    "actual_minutes": [90],
                }
            ),
            draft_seed=9,
        )
    assert seen == {"a": (9, None), "b": (9, None)}


# --- CLI --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "target", "formatter"),
    [
        (
            ["decisions", "--chip-board", "--season", "2025-26", "--models", _MODEL],
            "fplt.cli.run_chip_decision_board",
            "fplt.cli.format_chip_decision_scoreboard",
        ),
        (
            ["decisions", "--season", "2025-26", "--models", _MODEL],
            "fplt.cli.run_decision_bakeoff",
            "fplt.cli.format_decision_scoreboard",
        ),
        (
            ["sim-season", "--season", "2025-26"],
            "fplt.cli.run_chip_arm_sim_season",
            "fplt.cli.format_simulated_season_report",
        ),
    ],
)
def test_cli_draft_flags_pass_through(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    target: str,
    formatter: str,
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    with patch(target) as run_mock, patch(formatter, return_value="board"):
        try:
            for extra in ([], ["--draft-seed", "7", "--draft-noise", "0.4"]):
                main([*argv, *extra])
        finally:
            get_settings.cache_clear()
    first, second = run_mock.call_args_list
    assert (first.kwargs["draft_seed"], first.kwargs["draft_noise"]) == (None, None)
    assert (second.kwargs["draft_seed"], second.kwargs["draft_noise"]) == (7, 0.4)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--draft-noise", "0.4"], "draft_noise needs draft_seed"),
        (["--draft-seed", "1", "--draft-noise", "-1"], "positive number"),
        (["--draft-seed", "1", "--from-gw", "2"], "got first gameweek 2"),
    ],
)
def test_cli_draft_errors_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message: str,
) -> None:
    stage_chip_world(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        with (
            patch("fplt.optimise.decisions.run_decisions") as run_mock,
            pytest.raises(SystemExit) as exc,
        ):
            main(
                ["decisions", "--chip-board", "--season", CHIP_WORLD_SEASON]
                + ["--models", _MODEL, "--chip-rules-season", "2025-26", *extra]
            )
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    run_mock.assert_not_called()


def test_live_paths_never_mention_the_draft_seed() -> None:
    """Opt-in only: ops and automation never pass a draft seed or noise."""
    for package in ("automation", "ops"):
        paths = sorted((_REPO / "src" / "fplt" / package).rglob("*.py"))
        assert paths, package
        for path in paths:
            text = path.read_text(encoding="utf-8")
            for word in ("draft_seed", "draft-seed", "draft_noise", "draft-noise"):
                assert word not in text, f"{path} mentions {word}"
    production = (_REPO / "configs" / "ops" / "production.yaml").read_text("utf-8")
    assert "draft" not in production

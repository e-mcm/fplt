"""Metamorphic tests for the layered points path (fail-loud plan, C2).

Relations checked without knowing the right answer, on
``tests.builders.build_squad_league`` (full 15-man squads, so the hard
eleven-starter step does not force anyone on):

- **Duplicated rows.** Every staged table read by production
  (``dc_layered_v4``) can carry exact copies and restaged copies (same values,
  later ``available_at``, the #609 shape) without changing predictions.
- **Row order.** A seeded shuffle of any staged table changes nothing.
- **Zero-minutes player.** Adding a squad member who never plays and is
  flagged unavailable leaves every other player unchanged. Minutes, other
  points and involvement components are exactly inert (involvement weights
  are normalised over expected on-pitch involvement, so a player with no
  window minutes adds nothing to his team's total). The full Monte Carlo
  path draws one RNG stream per fixture (``seed_for``), so a new row shifts
  the draws made after it: minutes stay exact when the new row sorts last,
  points agree within Monte Carlo error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

import fplt.models.composite  # noqa: F401 — runs @register_model
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.distributions import enforce_hard_starters
from fplt.models.simulation import simulate_match
from fplt.models.spec import ModelSpec, get_component, get_model, load_model_specs
from fplt.models.universe import player_fixtures
from fplt.schemas.staged import STAGED_SCHEMAS
from fplt.scoring.rules import Rules
from tests.builders import (
    SQUAD_AS_OF,
    SQUAD_HORIZON,
    SQUAD_TEAMS,
    add_declared_sources,
    add_zero_minutes_player,
    build_squad_league,
    with_duplicated_rows,
    with_shuffled_rows,
    write_staged_unvalidated,
)
from tests.contracts.test_predictors import (
    _with_contract_params,  # pyright: ignore[reportPrivateUsage]
)

_PRODUCTION = "dc_layered_v4"
_KEYS = ["target_season", "target_gw", "player_key", "fixture_id"]
_TABLES = (
    "teams",
    "players",
    "gameweeks",
    "fixtures",
    "player_fixture_stats",
    "player_status",
    "match_odds",
)
# Sorts after every squad key (max 1415), so it is the last row of each of
# its fixtures and consumes the per-fixture RNG stream after everyone else.
_GHOST = 9001
_GHOST_TEAM = SQUAD_TEAMS[0]
_SLOTS = ("minutes", "involvement", "other")


def _spec(name: str = _PRODUCTION, n_sims: int = 200) -> ModelSpec:
    spec = load_model_specs()[name]
    return spec.model_copy(update={"params": {**spec.params, "n_sims": n_sims}})


def _predict(spec: ModelSpec, store: DataStore) -> pl.DataFrame:
    model = get_model(spec.kind)(spec)
    view = PITData(store).view(SQUAD_AS_OF)
    model.fit(view)
    return model.predict(view, SQUAD_HORIZON).sort(_KEYS)


def _component_specs(slot: str) -> list[ModelSpec]:
    """One component spec per kind for ``slot`` across registered layered specs."""
    found: dict[str, ModelSpec] = {}
    for spec in load_model_specs().values():
        if spec.components and slot in spec.components:
            component = spec.components[slot]
            found.setdefault(component.kind, component)
    # Contract overrides swap runners that need external weights for stubs.
    return [_with_contract_params(found[kind]) for kind in sorted(found)]


@pytest.fixture(scope="module")
def squad_tables(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pl.DataFrame]:
    """Staged tables of the squad league, built once per worker."""
    store = add_declared_sources(
        build_squad_league(DataStore(tmp_path_factory.mktemp("squad")))
    )
    return {
        name: store.read(name) for name in STAGED_SCHEMAS if store.path(name).exists()
    }


@pytest.fixture(scope="module")
def production_reference(
    tmp_path_factory: pytest.TempPathFactory, squad_tables: dict[str, pl.DataFrame]
) -> pl.DataFrame:
    """Production predictions on the untouched squad league."""
    root = tmp_path_factory.mktemp("squad_reference")
    return _predict(_spec(), write_staged_unvalidated(DataStore(root), squad_tables))


@pytest.fixture(scope="module")
def ghost_store(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """Squad league plus one zero-minutes, unavailable squad member."""
    store = add_declared_sources(
        build_squad_league(DataStore(tmp_path_factory.mktemp("squad_ghost")))
    )
    return add_zero_minutes_player(store, player_key=_GHOST, team_key=_GHOST_TEAM)


@pytest.fixture(scope="module")
def plain_store(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """Squad league written through ``DataStore.write`` (no variant)."""
    return add_declared_sources(
        build_squad_league(DataStore(tmp_path_factory.mktemp("squad_plain")))
    )


@pytest.mark.parametrize("table", _TABLES)
def test_production_ignores_duplicated_rows(
    table: str,
    tmp_path: Path,
    squad_tables: dict[str, pl.DataFrame],
    production_reference: pl.DataFrame,
) -> None:
    """Exact and restaged copies of one staged table leave predictions as-is."""
    tables = {**squad_tables, table: with_duplicated_rows(squad_tables[table])}
    got = _predict(_spec(), write_staged_unvalidated(DataStore(tmp_path), tables))
    assert got.equals(production_reference)


@pytest.mark.parametrize("table", _TABLES)
def test_production_ignores_row_order(
    table: str,
    tmp_path: Path,
    squad_tables: dict[str, pl.DataFrame],
    production_reference: pl.DataFrame,
) -> None:
    """A seeded shuffle of one staged table leaves predictions bit-identical."""
    tables = {**squad_tables, table: with_shuffled_rows(squad_tables[table], seed=7)}
    got = _predict(_spec(), write_staged_unvalidated(DataStore(tmp_path), tables))
    assert got.equals(production_reference)


def _asked(view: PITView) -> pl.DataFrame:
    return player_fixtures(view, SQUAD_HORIZON).select("player_key", "fixture_id")


def _minutes_frame(
    component: object, view: PITView, asked: pl.DataFrame
) -> pl.DataFrame:
    dist = component.predict(view, asked)  # type: ignore[attr-defined]
    return dist.keys.with_columns(pl.Series("pmf", dist.pmf.tolist()))


def _without_ghost(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(pl.col("player_key") != _GHOST)


def _fit(component_spec: ModelSpec, store: DataStore) -> tuple[object, PITView]:
    view = PITData(store).view(SQUAD_AS_OF)
    component = get_component(component_spec.kind)(component_spec)
    component.fit(view)
    return component, view


def test_zero_minutes_player_gets_a_point_mass_at_zero(ghost_store: DataStore) -> None:
    """Precondition for the inertness tests: production predicts 0 minutes."""
    component, view = _fit(_spec().components["minutes"], ghost_store)
    frame = _minutes_frame(component, view, _asked(view))
    ghost = frame.filter(pl.col("player_key") == _GHOST)
    assert ghost.height == 2  # one row per predicted GW
    for pmf in ghost["pmf"].to_list():
        assert pmf[0] == pytest.approx(1.0, abs=1e-12)


def test_production_minutes_ignore_a_zero_minutes_player(
    plain_store: DataStore, ghost_store: DataStore
) -> None:
    """Fit and predict with the extra player: everyone else's PMF is unchanged.

    His zero-minute rows fall in a run flagged unavailable, so the absence
    filter keeps them out of the pooled rates and logistic fits too.
    """
    minutes = _spec().components["minutes"]
    before_model, before_view = _fit(minutes, plain_store)
    after_model, after_view = _fit(minutes, ghost_store)
    before = _minutes_frame(before_model, before_view, _asked(before_view))
    after = _without_ghost(_minutes_frame(after_model, after_view, _asked(after_view)))
    joined = before.join(after, on=["player_key", "fixture_id"], validate="1:1")
    assert joined.height == before.height
    np.testing.assert_allclose(
        np.asarray(joined["pmf"].to_list()),
        np.asarray(joined["pmf_right"].to_list()),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "component_spec", _component_specs("minutes"), ids=lambda item: item.kind
)
def test_minutes_components_predict_rows_independently(
    component_spec: ModelSpec, ghost_store: DataStore
) -> None:
    """Asking about a zero-minutes player as well never changes other rows.

    Fit-time pooling may legitimately move (``lgbm_minutes`` trains on his
    zero rows), so this pins the predict-time half: the soft eleven-starter
    nudge and every team-level step must ignore a player with no minutes.
    """
    component, view = _fit(component_spec, ghost_store)
    asked = _asked(view)
    alone = _minutes_frame(component, view, _without_ghost(asked))
    together = _without_ghost(_minutes_frame(component, view, asked))
    joined = alone.join(together, on=["player_key", "fixture_id"], validate="1:1")
    assert joined.height == alone.height
    np.testing.assert_allclose(
        np.asarray(joined["pmf"].to_list()),
        np.asarray(joined["pmf_right"].to_list()),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "component_spec", _component_specs("other"), ids=lambda item: item.kind
)
def test_zero_minutes_player_leaves_other_points_unchanged(
    component_spec: ModelSpec, plain_store: DataStore, ghost_store: DataStore
) -> None:
    """Other-points components are per player: adding him changes no one else."""
    keys = ["player_key", "fixture_id", "minutes_bucket"]
    before_model, before_view = _fit(component_spec, plain_store)
    after_model, after_view = _fit(component_spec, ghost_store)
    before = before_model.predict(before_view, _asked(before_view)).sort(keys)  # type: ignore[attr-defined]
    after = _without_ghost(
        after_model.predict(after_view, _asked(after_view))  # type: ignore[attr-defined]
    ).sort(keys)
    assert after.equals(before)


@pytest.mark.parametrize(
    "component_spec", _component_specs("involvement"), ids=lambda item: item.kind
)
def test_zero_minutes_player_leaves_involvement_weights(
    component_spec: ModelSpec, ghost_store: DataStore
) -> None:
    """Asking about a player who never plays must not move teammates' weights."""
    component, view = _fit(component_spec, ghost_store)
    asked = _asked(view)
    alone = component.predict(view, _without_ghost(asked))  # type: ignore[attr-defined]
    together = _without_ghost(component.predict(view, asked))  # type: ignore[attr-defined]
    joined = alone.join(together, on=["player_key", "fixture_id"], validate="1:1")
    np.testing.assert_allclose(
        joined["goal_weight"], joined["goal_weight_right"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        joined["assist_weight"], joined["assist_weight_right"], rtol=0, atol=1e-12
    )


def _understat_tables(squad: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Squad league with Understat xG in place of FPL-native xG.

    ``involvement_xg`` prefers FPL ``expected_goals``; nulling it makes the
    Understat rows (the pre-2022-23 source) drive the xG rates.
    """
    stats = squad["player_fixture_stats"].with_columns(
        pl.lit(None, dtype=pl.Float64).alias("expected_goals"),
        pl.lit(None, dtype=pl.Float64).alias("expected_assists"),
    )
    played = stats.filter(pl.col("minutes") > 0).join(
        squad["players"].select("player_key", "team_key"),
        on="player_key",
        validate="m:1",
    )
    rng = np.random.default_rng(5)
    understat = pl.DataFrame(
        {
            "season": played["season"],
            "match_id": played["fixture_id"],
            "understat_player_id": played["player_key"],
            "player_key": played["player_key"],
            "team_key": played["team_key"],
            "xg": rng.gamma(1.0, 0.2, played.height).round(2),
            "xa": rng.gamma(1.0, 0.15, played.height).round(2),
            "shots": [1] * played.height,
            "key_passes": [1] * played.height,
            "xg_chain": [0.0] * played.height,
            "xg_buildup": [0.0] * played.height,
            "minutes": played["minutes"],
            "available_at": played["available_at"],
            "source": ["understat"] * played.height,
        }
    )
    return {
        **squad,
        "player_fixture_stats": stats,
        "understat_player_matches": understat,
    }


@pytest.mark.usefixtures("skip_coverage_check")
def test_involvement_xg_ignores_duplicated_understat_rows(
    tmp_path: Path, squad_tables: dict[str, pl.DataFrame]
) -> None:
    """Duplicated Understat rows must raise or leave the weights unchanged.

    FPL xG is nulled here (a pre-2022-23 season), below the involvement
    spec's F4 floor, so the coverage check is off: this tests the rows only.
    """
    tables = _understat_tables(squad_tables)
    involvement = _spec().components["involvement"]
    plain = write_staged_unvalidated(DataStore(tmp_path / "plain"), tables)
    doubled = write_staged_unvalidated(
        DataStore(tmp_path / "doubled"),
        {
            **tables,
            "understat_player_matches": with_duplicated_rows(
                tables["understat_player_matches"]
            ),
        },
    )
    weights = []
    for store in (plain, doubled):
        component, view = _fit(involvement, store)
        weights.append(component.predict(view, _asked(view)))  # type: ignore[attr-defined]
    joined = weights[0].join(
        weights[1], on=["player_key", "fixture_id"], validate="1:1"
    )
    assert joined.height == weights[0].height
    for column in ("goal_weight", "assist_weight"):
        np.testing.assert_allclose(
            joined[column], joined[f"{column}_right"], rtol=0, atol=1e-12
        )


@pytest.mark.slow
def test_zero_minutes_player_full_layered_path(
    plain_store: DataStore, ghost_store: DataStore
) -> None:
    """Production end to end: he scores nothing and moves no one beyond MC error.

    One RNG stream per fixture (``seed_for``) means the new last row shifts
    every draw made after the minutes draw. Minutes columns are therefore
    exact; points, goals and clean sheets agree within five Monte Carlo
    standard errors of the difference of two independent runs.
    """
    n_sims = 1000
    spec = _spec(n_sims=n_sims)
    before = _predict(spec, plain_store)
    after = _predict(spec, ghost_store)
    ghost = after.filter(pl.col("player_key") == _GHOST)
    assert ghost.height == 2
    assert ghost["xpts"].to_list() == [0.0, 0.0]
    assert ghost["p_played"].to_list() == [0.0, 0.0]
    joined = before.join(_without_ghost(after), on=_KEYS, validate="1:1")
    assert joined.height == before.height
    for column in ("p_played", "p_60"):
        assert joined[column].to_list() == joined[f"{column}_right"].to_list()
    spread = np.sqrt(2.0 / n_sims) * np.maximum(
        joined["xpts_sd"].to_numpy(), joined["xpts_sd_right"].to_numpy()
    )
    gap = np.abs(joined["xpts"].to_numpy() - joined["xpts_right"].to_numpy())
    assert np.all(gap <= 5.0 * spread + 1e-9)
    for column in ("p_goal", "p_assist", "p_cs", "p_haul"):
        first = joined[column].to_numpy()
        second = joined[f"{column}_right"].to_numpy()
        mean = (first + second) / 2.0
        tolerance = 5.0 * np.sqrt(2.0 * mean * (1.0 - mean) / n_sims) + 2.0 / n_sims
        assert np.all(np.abs(first - second) <= tolerance), column


_POSITIONS = ("GK", "DEF", "MID", "FWD")
_RULES = Rules.for_season("2024-25")


@st.composite
def _match(draw: st.DrawFn) -> dict[str, object]:
    """A small random fixture for ``simulate_match``."""
    players = draw(st.integers(min_value=2, max_value=6))
    sims = draw(st.integers(min_value=1, max_value=25))
    weight = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
    sides = draw(
        st.lists(st.sampled_from(("home", "away")), min_size=players, max_size=players)
    )
    return {
        "sides": sides,
        "positions": draw(
            st.lists(st.sampled_from(_POSITIONS), min_size=players, max_size=players)
        ),
        "goal": draw(st.lists(weight, min_size=players, max_size=players)),
        "assist": draw(st.lists(weight, min_size=players, max_size=players)),
        "minutes": np.asarray(
            draw(
                st.lists(
                    st.lists(
                        st.sampled_from((0, 20, 60, 90)), min_size=sims, max_size=sims
                    ),
                    min_size=players,
                    max_size=players,
                )
            ),
            dtype=np.int64,
        ),
        "scores": np.asarray(
            draw(
                st.lists(
                    st.tuples(st.integers(0, 4), st.integers(0, 4)),
                    min_size=sims,
                    max_size=sims,
                )
            ),
            dtype=np.int64,
        ),
        "other": np.asarray(
            draw(
                st.lists(
                    st.tuples(st.just(0.0), weight, weight),
                    min_size=players,
                    max_size=players,
                )
            ),
            dtype=np.float64,
        ),
        "insert_at": draw(st.integers(min_value=0, max_value=players)),
        # He joins a side that already has players. A side with no rows at
        # all skips its allocation loop (and its RNG draws) entirely, which
        # never happens for a real squad.
        "ghost_side": draw(st.sampled_from(sides)),
        "seed": draw(st.integers(min_value=0, max_value=2**32 - 1)),
    }


def _simulate(match: dict[str, object], *, ghost: bool, cs_void: float, last: bool):
    sides = list(match["sides"])  # type: ignore[arg-type]
    positions = list(match["positions"])  # type: ignore[arg-type]
    goal = list(match["goal"])  # type: ignore[arg-type]
    assist = list(match["assist"])  # type: ignore[arg-type]
    minutes = np.asarray(match["minutes"])
    other = np.asarray(match["other"])
    keys = list(range(1, len(sides) + 1))
    if ghost:
        at = len(sides) if last else int(match["insert_at"])  # type: ignore[arg-type]
        sides.insert(at, str(match["ghost_side"]))
        positions.insert(at, "FWD")
        goal.insert(at, 0.9)
        assist.insert(at, 0.9)
        keys.insert(at, 999)
        minutes = np.insert(minutes, at, 0, axis=0)
        other = np.insert(other, at, (0.0, 1.0, 2.0), axis=0)
    players = pl.DataFrame(
        {
            "player_key": keys,
            "side": sides,
            "position": positions,
            "goal_weight": goal,
            "assist_weight": assist,
        }
    )
    result = simulate_match(
        np.asarray(match["scores"]),
        players,
        minutes,
        other,
        _RULES,
        np.random.default_rng(int(match["seed"])),  # type: ignore[arg-type]
        own_goal_weight=0.05,
        p_assist=0.75,
        cs_red_void_prob=cs_void,
        conceded_mode="played",
    )
    keep = result.player_key != 999
    return result, keep


@given(match=_match())
def test_simulator_ignores_a_zero_minutes_player_anywhere(
    match: dict[str, object],
) -> None:
    """Goal / assist draws are per simulation, not per player, so a zero-minute
    row (with any weight) inserted at any position changes no one else."""
    base, _ = _simulate(match, ghost=False, cs_void=0.0, last=False)
    extra, keep = _simulate(match, ghost=True, cs_void=0.0, last=False)
    for field in ("points", "goals", "assists", "clean_sheets"):
        np.testing.assert_array_equal(getattr(extra, field)[keep], getattr(base, field))
    np.testing.assert_array_equal(extra.unattributed_home, base.unattributed_home)
    np.testing.assert_array_equal(extra.unattributed_away, base.unattributed_away)
    assert not np.any(extra.goals[~keep])
    assert not np.any(extra.assists[~keep])


@given(match=_match())
def test_simulator_with_cs_void_ignores_a_trailing_zero_minutes_player(
    match: dict[str, object],
) -> None:
    """The red-card void draws a ``(players, sims)`` block, so a new last row
    leaves the earlier rows' draws, and their points, unchanged."""
    base, _ = _simulate(match, ghost=False, cs_void=0.3, last=True)
    extra, keep = _simulate(match, ghost=True, cs_void=0.3, last=True)
    for field in ("points", "goals", "assists", "clean_sheets"):
        np.testing.assert_array_equal(getattr(extra, field)[keep], getattr(base, field))


@given(match=_match(), tiebreak=st.integers(min_value=0, max_value=2**32 - 1))
def test_hard_starters_ignore_a_zero_weight_player(
    match: dict[str, object], tiebreak: int
) -> None:
    """A row with zero start weight and zero minutes is never promoted and
    never displaces anyone, wherever it sits (tie-break noise aligned)."""
    minutes = np.asarray(match["minutes"])
    players = minutes.shape[0]
    rng = np.random.default_rng(tiebreak)
    teams = rng.integers(0, 2, size=players)
    weights = rng.random(players)
    positions = np.asarray(match["positions"])
    noise = rng.random(players)
    at = int(match["insert_at"])  # type: ignore[arg-type]
    base = enforce_hard_starters(
        minutes,
        teams,
        weights,
        np.random.default_rng(0),
        positions=positions,
        target=3,
        tiebreak_noise=noise,
    )
    extra = enforce_hard_starters(
        np.insert(minutes, at, 0, axis=0),
        np.insert(teams, at, int(teams[0])),
        np.insert(weights, at, 0.0),
        np.random.default_rng(0),
        positions=np.insert(positions, at, "MID"),
        target=3,
        tiebreak_noise=np.insert(noise, at, 0.5),
    )
    np.testing.assert_array_equal(np.delete(extra, at, axis=0), base)
    assert not np.any(extra[at])

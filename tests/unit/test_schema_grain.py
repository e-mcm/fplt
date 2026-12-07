"""Meta-test: every pandera model under ``fplt.schemas`` declares its grain.

A frame with no stated row identity lets a duplicate through validation, and
the duplicate is found later as a multiplied sum (#62, #115, #379, #609).
Design §4 "Declared grain (A2)": every ``pa.DataFrameModel`` declares its
grain as ``Config.unique``, so a duplicate fails where the table is produced.

A model with no row identity (a key mixin, a record log) sets the private
class attribute ``_grain_exempt = True`` on itself instead; pandera ignores
private attributes, and a subclass does not inherit the exemption. A model
with both ``Config.unique`` and ``_grain_exempt`` fails.

``schema_grain_allowlist.txt`` holds the models that predate this test and
must only shrink. A listed model that gains ``Config.unique`` (or
``_grain_exempt``) must leave the list (the stale check fails until it does).

Staged schemas declare no separate entity key: it is ``Config.unique``
without ``available_at`` (``fplt.schemas.staged.entity_key``).
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from datetime import UTC, datetime
from pathlib import Path

import pandera.polars as pa
import polars as pl
import pytest

import fplt.schemas
from fplt.data.store import DataStore
from fplt.schemas.experiment_results import ArmMetricsSchema, PerUnitDiffSchema
from fplt.schemas.forecast_scores import ForecastScoreAggSchema
from fplt.schemas.last_week import LastWeekReliabilitySchema
from fplt.schemas.staged import (
    COLLAPSE_UNCHANGED_KEYS,
    STAGED_SCHEMAS,
    TABLE_KEYS,
    entity_key,
    grain,
)
from fplt.schemas.this_week import ThisWeekTransferSchema

_ALLOWLIST = Path(__file__).with_name("schema_grain_allowlist.txt")

ModelKey = str  # "<module under fplt.schemas>::<ClassName>"


def _models() -> dict[ModelKey, type[pa.DataFrameModel]]:
    """Every ``DataFrameModel`` subclass defined in a module of ``fplt.schemas``."""
    found: dict[ModelKey, type[pa.DataFrameModel]] = {}
    prefix = f"{fplt.schemas.__name__}."
    for info in pkgutil.walk_packages(fplt.schemas.__path__, prefix):
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            if (
                inspect.isclass(obj)
                and issubclass(obj, pa.DataFrameModel)
                and obj is not pa.DataFrameModel
                and obj.__module__ == module.__name__
            ):
                found[f"{info.name.removeprefix(prefix)}::{name}"] = obj
    return found


def _grain(model: type[pa.DataFrameModel]) -> list[str]:
    """``Config.unique`` as a list (pandera allows a bare column name)."""
    unique = model.to_schema().unique
    if unique is None:
        return []
    return [unique] if isinstance(unique, str) else list(unique)


def _exempt(model: type[pa.DataFrameModel]) -> bool:
    """``_grain_exempt = True`` set on the model itself, not inherited."""
    return vars(model).get("_grain_exempt") is True


def _load_allowlist(text: str) -> set[ModelKey]:
    """Parse ``<module>::<ClassName>`` lines; ``#`` starts a comment."""
    allowed: set[ModelKey] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        module, sep, name = line.partition("::")
        if not sep or not module or not name.isidentifier():
            raise ValueError(f"line {lineno}: expected '<module>::<ClassName>'")
        if line in allowed:
            raise ValueError(f"line {lineno}: duplicate entry {line}")
        allowed.add(line)
    return allowed


def _problems(
    models: dict[ModelKey, type[pa.DataFrameModel]], allowed: set[ModelKey]
) -> list[str]:
    """Explain every model without a grain and every stale allowlist entry."""
    problems: list[str] = []
    for key in sorted(models.keys() | allowed):
        if key not in models:
            problems.append(f"{key}: no such model. Remove it from {_ALLOWLIST.name}.")
            continue
        keyed, exempt = bool(_grain(models[key])), _exempt(models[key])
        if keyed and exempt:
            problems.append(
                f"{key}: declares Config.unique and _grain_exempt. Keep one."
            )
        elif (keyed or exempt) and key in allowed:
            what = "Config.unique" if keyed else "_grain_exempt"
            problems.append(
                f"{key}: declares {what} now. Remove it from {_ALLOWLIST.name}."
            )
        elif not (keyed or exempt or key in allowed):
            problems.append(
                f"{key}: no grain. Declare the row identity as Config.unique."
            )
    return problems


def test_discovery_finds_models() -> None:
    models = _models()
    assert "predictions::PredictionSchema" in models
    assert "staged::PlayersSchema" in models
    # Subclasses inherit their parent's grain through Config.
    assert _grain(models["run_components::ComponentMinutesSchema"])


def test_every_schema_declares_grain() -> None:
    problems = _problems(_models(), _load_allowlist(_ALLOWLIST.read_text("utf-8")))
    assert not problems, "\n".join(problems)


def test_grain_columns_exist() -> None:
    bad = [
        f"{key}: Config.unique names {sorted(missing)}, not columns"
        for key, model in sorted(_models().items())
        if (missing := set(_grain(model)) - set(model.to_schema().columns))
    ]
    assert not bad, "\n".join(bad)


class _Keyed(pa.DataFrameModel):
    a: int

    class Config(pa.DataFrameModel.Config):
        unique = "a"


class _Bare(pa.DataFrameModel):
    a: int


class _Exempt(pa.DataFrameModel):
    a: int

    _grain_exempt = True


class _ExemptChild(_Exempt):
    b: int


class _Both(pa.DataFrameModel):
    a: int

    _grain_exempt = True

    class Config(pa.DataFrameModel.Config):
        unique = "a"


def test_grain_accepts_bare_column_name() -> None:
    assert _grain(_Keyed) == ["a"]
    assert _grain(_Bare) == []


def test_problems_flag_missing_stale_and_unknown() -> None:
    models: dict[ModelKey, type[pa.DataFrameModel]] = {
        "m::Keyed": _Keyed,
        "m::Bare": _Bare,
    }
    assert _problems(models, {"m::Bare"}) == []
    assert _problems(models, set()) == [
        "m::Bare: no grain. Declare the row identity as Config.unique."
    ]
    stale = _problems(models, {"m::Bare", "m::Keyed", "m::Gone"})
    assert [line.split(":", 3)[2].strip() for line in stale] == ["Gone", "Keyed"]


def test_problems_accept_exempt_and_reject_both() -> None:
    assert _exempt(_Exempt)
    assert _Exempt.to_schema().columns.keys() == {"a"}  # pandera ignores it
    assert not _exempt(_ExemptChild)  # the exemption is not inherited
    models: dict[ModelKey, type[pa.DataFrameModel]] = {
        "m::Exempt": _Exempt,
        "m::Child": _ExemptChild,
        "m::Both": _Both,
    }
    assert _problems(models, {"m::Child"}) == [
        "m::Both: declares Config.unique and _grain_exempt. Keep one."
    ]
    assert _problems({"m::Exempt": _Exempt}, {"m::Exempt"}) == [
        f"m::Exempt: declares _grain_exempt now. Remove it from {_ALLOWLIST.name}."
    ]
    assert _problems({"m::Child": _ExemptChild}, set()) == [
        "m::Child: no grain. Declare the row identity as Config.unique."
    ]


def test_load_allowlist_parses_and_rejects() -> None:
    text = "# header\n\nstaged::PlayersSchema  # reason\nl2::L2StandardKeys\n"
    assert _load_allowlist(text) == {"staged::PlayersSchema", "l2::L2StandardKeys"}
    with pytest.raises(ValueError, match="line 1"):
        _load_allowlist("PlayersSchema\n")
    with pytest.raises(ValueError, match="duplicate"):
        _load_allowlist("a::B\na::B\n")


def _assert_grain_rejects_duplicate(
    model: type[pa.DataFrameModel], row: dict[str, object]
) -> None:
    """One row validates; the same row twice fails on ``Config.unique``."""
    model.validate(pl.DataFrame([row]))
    with pytest.raises(pa.errors.SchemaError, match="not unique"):
        model.validate(pl.DataFrame([row, row]))


def test_experiment_results_reject_duplicate_rows() -> None:
    arm = {
        "arm": "treatment",
        "window": "primary",
        "metric": "rmse",
        "value": 1.0,
        "se": None,
        "n": 10,
        "stage": "prediction",
        "schema_version": 1,
    }
    _assert_grain_rejects_duplicate(ArmMetricsSchema, arm)
    # The same metric at another stage is another row.
    ArmMetricsSchema.validate(pl.DataFrame([arm, {**arm, "stage": "components"}]))
    unit = {
        "treatment_arm": "treatment",
        "control_arm": "control",
        "window": "primary",
        "metric": "points",
        "unit_season": "2025-26",
        "unit_gw": 3,
        "player_key": None,
        "diff": 0.5,
        "stage": "decision",
        "schema_version": 1,
    }
    _assert_grain_rejects_duplicate(PerUnitDiffSchema, unit)
    # Per-player rows of one GW differ by player_key.
    PerUnitDiffSchema.validate(
        pl.DataFrame([{**unit, "player_key": 1}, {**unit, "player_key": 2}])
    )


def test_null_gw_season_to_date_rows_are_one_key() -> None:
    """A null ``gw`` (season-to-date) is one key value: two such rows clash."""
    std = {
        "model_id": "m",
        "season": "2025-26",
        "gw": None,
        "slice": "all",
        "metric": "mean_rps",
        "value": 0.2,
        "ci_lo": None,
        "ci_hi": None,
        "n": 100,
        "schema_version": 1,
    }
    _assert_grain_rejects_duplicate(ForecastScoreAggSchema, std)
    ForecastScoreAggSchema.validate(pl.DataFrame([std, {**std, "gw": 3}]))


def test_report_tables_reject_duplicate_rows() -> None:
    reliability = {
        "event": "played",
        "pred_bin": "0.9-1.0",
        "mean_pred": 0.95,
        "observed": 0.9,
        "n": 40,
    }
    _assert_grain_rejects_duplicate(LastWeekReliabilitySchema, reliability)
    LastWeekReliabilitySchema.validate(
        pl.DataFrame([reliability, {**reliability, "event": "goal"}])
    )
    pair = {
        "player_key_out": 1,
        "player_key_in": 2,
        "name_out": "A",
        "name_in": "B",
        "price_out": 5.0,
        "price_in": 6.0,
        "xpts_out": 3.0,
        "xpts_in": 4.0,
        "delta_xpts": 1.0,
    }
    _assert_grain_rejects_duplicate(ThisWeekTransferSchema, pair)


# TABLE_KEYS as literally written before it was derived from Config.unique.
_TABLE_KEYS_BEFORE_A2 = {
    "players": ["season", "player_key", "available_at"],
    "teams": ["season", "team_key", "available_at"],
    "gameweeks": ["season", "gw", "available_at"],
    "fixtures": ["season", "fixture_id", "available_at"],
    "player_status": ["season", "player_key", "available_at"],
    "player_fixture_stats": ["season", "player_key", "fixture_id", "available_at"],
    "understat_player_matches": [
        "season",
        "match_id",
        "understat_player_id",
        "available_at",
    ],
    "understat_team_matches": ["season", "match_id", "team_key", "available_at"],
    "player_injuries": ["season", "api_player_id", "api_fixture_id", "available_at"],
    "player_transfers": ["season", "gw", "player_key", "available_at"],
    "match_odds": [
        "season",
        "team_h_key",
        "team_a_key",
        "kickoff_time",
        "odds_kind",
        "available_at",
    ],
    "predicted_lineups": [
        "season",
        "team_key",
        "fixture_id",
        "player_key",
        "available_at",
    ],
    "competition_fixtures": ["season", "api_fixture_id", "available_at"],
    "player_fixture_outcomes": ["season", "fixture_id", "player_key"],
    "fixture_outcomes": ["season", "fixture_id"],
}


def test_table_keys_derived_from_grain_are_unchanged() -> None:
    """Deriving ``TABLE_KEYS`` from ``Config.unique`` keeps every key and order."""
    assert TABLE_KEYS == _TABLE_KEYS_BEFORE_A2
    assert list(TABLE_KEYS) == list(STAGED_SCHEMAS)


@pytest.mark.parametrize("name", sorted(STAGED_SCHEMAS))
def test_staged_grain_is_entity_key_then_available_at(name: str) -> None:
    """A staged grain is its entity key, plus ``available_at`` last if versioned.

    ``source`` stays out of the entity key: two sources staging one entity
    dedupe at staging, so ``PITView`` sees the entity once (design §4).
    """
    keys = grain(STAGED_SCHEMAS[name])
    entity = entity_key(name)
    assert keys in (entity, [*entity, "available_at"])
    assert entity
    assert "source" not in entity
    assert not _exempt(STAGED_SCHEMAS[name])  # a staged table always has a grain


# COLLAPSE_UNCHANGED_KEYS as literally written before it was derived, plus
# player_transfers (FPL API snapshot rows, STAGING_VERSION 8).
_COLLAPSE_UNCHANGED_KEYS_BEFORE_A2 = {
    "player_fixture_stats": ["season", "player_key", "fixture_id"],
    "match_odds": ["season", "team_h_key", "team_a_key", "kickoff_time", "odds_kind"],
    "player_transfers": ["season", "gw", "player_key"],
}


def test_collapse_keys_derived_from_entity_key_are_unchanged() -> None:
    assert COLLAPSE_UNCHANGED_KEYS == _COLLAPSE_UNCHANGED_KEYS_BEFORE_A2
    assert list(COLLAPSE_UNCHANGED_KEYS) == list(_COLLAPSE_UNCHANGED_KEYS_BEFORE_A2)


def test_staged_write_rejects_duplicate_grain(tmp_path: Path) -> None:
    """A batch with two rows for one player at one capture fails validation."""
    row = {
        "season": "2025-26",
        "player_key": 1,
        "element_id": 1,
        "team_key": 3,
        "position": "MID",
        "web_name": "A",
        "available_at": datetime(2025, 8, 1, tzinfo=UTC),
        "source": "fpl_api",
    }
    frame = pl.DataFrame([row, {**row, "web_name": "B"}])
    with pytest.raises(pa.errors.SchemaError, match="not unique"):
        DataStore(tmp_path).write("players", frame)
    assert not DataStore(tmp_path).path("players").exists()


def test_grain_reads_config_unique() -> None:
    assert grain(_Keyed) == ["a"]
    assert grain(STAGED_SCHEMAS["fixture_outcomes"]) == ["season", "fixture_id"]
    with pytest.raises(ValueError, match="_Bare declares no Config.unique"):
        grain(_Bare)

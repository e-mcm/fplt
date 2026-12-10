"""Shared six-club squad and memoised plans for optimiser unit tests.

Plan and chip tests build the same 30-player draft, then often solve that
draft again to read one field. :func:`six_club_pool` and
:func:`selected_six_club` build that squad once per process.
:func:`memo_plan_squad` solves each distinct ``plan_squad`` input once and
returns that plan again. Call ``plan_squad`` directly when the test's point
is a fresh HiGHS run (solver determinism, the terminal-value property, the
H=8 free-hit reoptimise).
"""

from __future__ import annotations

import hashlib
import io
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel

from fplt.optimise.plan import GameweekPlan, plan_squad
from fplt.optimise.squad import SquadSelection, select_squad
from tests.builders import stage_chip_world, write_chip_world_predictions

_PLANS: dict[object, GameweekPlan] = {}
_CHIP_WORLD_MODEL = "rolling_mean_v1"


def six_club_pool() -> pl.DataFrame:
    """Return the shared 6×5 club pool (cached per process).

    Clubs 1–6, five players each (GK, DEF, DEF, MID, FWD), prices
    ``40 + club``, xPts ``club`` plus one for defenders.
    """
    return _six_club_pool()


def selected_six_club() -> SquadSelection:
    """Return the initial ``select_squad`` of :func:`six_club_pool`."""
    return _selected_six_club()


def memo_plan_squad(*args: Any, **kwargs: Any) -> GameweekPlan:
    """Solve ``plan_squad`` once per distinct input and reuse that plan.

    Same arguments (frames, squad state, horizon, chip windows, HiGHS
    options) return the identical ``GameweekPlan``. A different argument
    solves again. Exceptions are not cached.
    """
    key = (_freeze(args), _freeze(kwargs))
    cached = _PLANS.get(key)
    if cached is not None:
        return cached
    solved = plan_squad(*args, **kwargs)
    _PLANS[key] = solved
    return solved


def install_decision_plan_memo(monkeypatch: Any) -> None:
    """Point ``decisions.plan_squad`` at :func:`memo_plan_squad` for one test.

    ``run_plan`` / ``simulate_decisions`` then reuse a plan when a later call
    in the same process builds the same problem. Tests that patch
    ``plan_squad`` themselves still replace this.
    """
    monkeypatch.setattr("fplt.optimise.decisions.plan_squad", memo_plan_squad)


def copy_chip_world(dest: Path) -> None:
    """Copy the shared chip-timing world (rolling-mean ledger included).

    The staged GW1–9 chip world is built once per process. ``dest`` is the
    test's own data dir; later writes stay there.
    """
    shutil.copytree(_chip_world_template(), dest, dirs_exist_ok=True)


@lru_cache(maxsize=1)
def _six_club_pool() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    player = 1
    for club in range(1, 7):
        for position in ("GK", "DEF", "DEF", "MID", "FWD"):
            rows.append(
                {
                    "player_key": player,
                    "position": position,
                    "team_key": club,
                    "price": 40 + club,
                    "xpts": float(club + (1 if position == "DEF" else 0)),
                }
            )
            player += 1
    return pl.DataFrame(rows)


@lru_cache(maxsize=1)
def _selected_six_club() -> SquadSelection:
    return select_squad(_six_club_pool())


@lru_cache(maxsize=1)
def _chip_world_template() -> str:
    path = Path(tempfile.mkdtemp(prefix="fplt-chip-world-"))
    stage_chip_world(path)
    write_chip_world_predictions(path, _CHIP_WORLD_MODEL)
    return str(path)


def _freeze(value: object) -> object:
    """Stable key for plan inputs. Equal frames match regardless of row order."""
    if isinstance(value, pl.DataFrame):
        # Row order from a parquet read is not part of the squad problem.
        ordered = value
        try:
            ordered = value.sort(value.columns)
        except pl.exceptions.InvalidOperationError:
            ordered = value
        buf = io.BytesIO()
        ordered.write_ipc(buf)
        digest = hashlib.sha256(buf.getvalue()).hexdigest()
        return ("df", ordered.shape, digest)
    if isinstance(value, BaseModel):
        return ("model", type(value).__qualname__, _freeze(value.model_dump()))
    if is_dataclass(value) and not isinstance(value, type):
        return (
            "dc",
            type(value).__qualname__,
            tuple(
                (field.name, _freeze(getattr(value, field.name)))
                for field in fields(value)
            ),
        )
    if isinstance(value, Mapping):
        items = tuple(
            sorted((_freeze(key), _freeze(item)) for key, item in value.items())
        )
        return ("map", items)
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_freeze(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted((_freeze(item) for item in value), key=repr)))
    if isinstance(value, float):
        return ("f", repr(value))
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return ("repr", type(value).__qualname__, repr(value))

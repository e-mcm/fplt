"""Coverage universe of a staged table (F4 coverage contract, design §5.2).

Each staged schema declares, next to its ``Config.unique`` grain, which
entities it is expected to cover, in the private class attribute
``_coverage_universe`` (pandera treats public class attributes as columns).
``fplt.schemas.staged.coverage_universe`` reads it. The F4 check measures a
declared ``(table, column)`` as the share of those expected entities that have
a visible row with a non-null value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Entity = Literal["gameweek", "fixture", "team", "player", "season"]
Timing = Literal["snapshot", "result"]

# Column of a staged table that names each entity kind.
ENTITY_KEY: dict[str, tuple[str, ...]] = {
    "gameweek": ("gw",),
    "fixture": ("fixture_id",),
    "team": ("team_key",),
    "player": ("player_key",),
    "season": (),
}


@dataclass(frozen=True)
class CoverageUniverse:
    """Which entities a staged table is expected to cover.

    The expected entities of one check come from the schedule (``gameweeks``
    and ``fixtures``, latest version at the cutoff) over the check's scope
    gameweeks:

    - ``gameweek``: each scope GW that has a ``gameweeks`` row.
    - ``fixture``: each fixture in the scope GWs.
    - ``team``: each team playing in those fixtures.
    - ``player``: each player whose team plays in them (as
      ``fplt.models.universe.player_fixtures``).
    - ``season``: no entity list. For sparse tables, where a missing row is
      itself a value (no injury, no cup game): coverage is the non-null share
      of the season's visible rows, and 0 when the season has none.

    The scope GWs depend on the phase and on ``timing``. At fit, each training
    season's finished GWs. At predict, a ``snapshot`` table (its rows exist
    before the match) is measured per target GW; a ``result`` table (its rows
    describe played matches, so no target GW has any) is measured over the
    finished GWs of the as-of season.

    Attributes:
        entity: Kind of entity expected.
        timing: ``snapshot`` or ``result``, as above.
        fallback_key: Columns that match a row to its fixture when the
            ``fixture_id`` key is null, on the kickoff date as
            ``odds_poisson.join_odds`` does. Only for ``fixture`` tables.
        first_target_only: At predict, measure only the first target GW of
            the horizon (``match_odds``: odds exist for about the next round;
            later GWs keep the model's own probabilities; owner decision
            2026-12-07). Only for ``snapshot`` tables.

    Raises:
        ValueError: ``fallback_key`` is set on a table that is not
            fixture-grain, or does not name the two teams and the kickoff;
            or ``first_target_only`` is set on a ``result`` table.
    """

    entity: Entity
    timing: Timing = "snapshot"
    fallback_key: tuple[str, ...] = ()
    first_target_only: bool = False

    def __post_init__(self) -> None:
        """Check the fallback key and the first-target option."""
        if self.first_target_only and self.timing != "snapshot":
            raise ValueError("first_target_only applies to snapshot tables only")
        if self.fallback_key and (
            self.entity != "fixture"
            or set(self.fallback_key) != {"team_h_key", "team_a_key", "kickoff_time"}
        ):
            raise ValueError(
                "fallback_key must be (team_h_key, team_a_key, kickoff_time) "
                f"on a fixture universe, got {self.fallback_key} on {self.entity}"
            )

    @property
    def key(self) -> tuple[str, ...]:
        """Columns of the table that name the entity (empty for ``season``).

        Key columns are measured by matching rows to entities, not by their
        null count: a row whose key is null matches no entity unless its
        ``fallback_key`` does.
        """
        return ENTITY_KEY[self.entity]

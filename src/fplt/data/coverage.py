"""Named error for a declared source with too little data (F4, design §5.2)."""

from __future__ import annotations


class MissingDataError(RuntimeError):
    """A staged column has too few non-null values at the cutoff.

    A ``RuntimeError``, not a ``ValueError``, so broad error handlers in model
    code cannot swallow it (design §5.2, F4).

    Attributes:
        table: Staged table that was read.
        column: Column whose values are missing.
        season: Season checked.
        gw: Target gameweek, or ``None`` for a training-season check.
        coverage: Share of expected entities with a non-null value.
        required: Floor the coverage had to reach.
    """

    def __init__(
        self,
        table: str,
        column: str,
        season: str,
        gw: int | None,
        coverage: float,
        required: float,
    ) -> None:
        where = f"season {season}" if gw is None else f"{season} GW{gw}"
        super().__init__(
            f"{table}.{column} covers {coverage:.1%} of expected entities in "
            f"{where}, below the required {required:.1%}"
        )
        self.table = table
        self.column = column
        self.season = season
        self.gw = gw
        self.coverage = coverage
        self.required = required

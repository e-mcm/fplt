"""xG/xA involvement shares blended with FPL goals and assists.

When FPL-native ``expected_goals`` / ``expected_assists`` are visible on
``player_fixture_stats``, goal and assist rates mix those Opta xG/xA per 90
with shrunk FPL goals/assists (``xg_blend``). Understat match rows fill gaps
for players with no FPL xG yet. Players with neither keep the FPL-only rates.
``own_goal_weight`` and ``p_assist`` are estimated from the same visible
history so the layered simulator can drop the YAML guesses.
"""

from __future__ import annotations

from typing import ClassVar

import polars as pl

from fplt.data.pit import PITView
from fplt.models.component_params import (
    InvolvementXgParams,
    InvolvementXgV2Params,
    parse_component_params,
)
from fplt.models.components.involvement.rates import (
    POSITIONS,
    MissFallback,
    MissingInvolvementRateError,
    appearance_history,
    current_teams,
    latest_rows,
    mean_nineties,
    penalty_takers,
    position_goal_assist_rates,
    set_piece_takers,
    shrunk_rate,
    team_weights,
    validated_involvement,
)
from fplt.models.spec import ModelSpec, register_component
from fplt.schemas.components import INVOLVEMENT_COLUMNS

_DEFAULT_OWN_GOAL = 0.05
_DEFAULT_P_ASSIST = 0.75
# One Understat player-match entity (``TABLE_KEYS`` minus ``available_at``).
_UNDERSTAT_MATCH_KEY = ["season", "match_id", "understat_player_id"]


class InvolvementXg:
    """Team-relative goal/assist weights from FPL/Understat xG/xA plus FPL.

    ``window`` and ``shrinkage`` match ``InvolvementShares``. ``xg_blend`` in
    ``[0, 1]`` is the weight on the xG rate when both signals exist.
    Preference for the xG signal: FPL-native ``expected_goals`` /
    ``expected_assists`` on ``player_fixture_stats``, then Understat
    ``understat_player_matches``. ``penalty_bonus`` is added to the blended
    goal rate for the primary penalty taker (``penalties_order == 1``),
    falling back to a visible penalty miss when order is null. Set
    ``use_penalties_order: false`` to force the miss-only heuristic for A/B
    (default ``true``). When ``use_penalty_event`` is true, skip the rate
    bump and expose ``p_penalty`` / ``penalty_taker_keys`` so the simulator
    can allocate a fraction of goals as penalties. Optional
    ``use_set_piece_orders`` adds ``set_piece_bonus`` for primary corner /
    free-kick takers (default off). After ``fit``, ``own_goal_weight`` and
    ``p_assist`` hold calibrated simulator knobs (defaults when history is
    empty).

    ``new_player_prior`` sets the rate of an asked player with no visible
    appearance row. ``"zero"`` (default) forecasts him to never score or
    assist. ``"position"`` gives him his position's blended per-90 rate: the
    shrinkage target, so exactly what a listed player with no minutes gets.
    Penalty and set-piece bonuses are added on top. In that mode a player
    whose position has no rate while other positions do, or who is not in
    ``players``, raises ``MissingInvolvementRateError``. Before any minutes
    are visible no position has a rate and the team still splits evenly.
    """

    can_read: ClassVar[frozenset[str]] = frozenset(
        {
            "players",
            "fixtures",
            "player_status",
            "player_fixture_stats",
            "understat_player_matches",
        }
    )
    must_read: ClassVar[frozenset[str]] = frozenset()

    _params_model: ClassVar[type[InvolvementXgParams]] = InvolvementXgParams

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        params = parse_component_params(self._params_model, spec.params)
        self._miss_fallback: MissFallback = (
            params.penalty_miss_fallback
            if isinstance(params, InvolvementXgV2Params)
            else "any_null"
        )
        self._window = params.window
        self._shrinkage = params.shrinkage
        self._penalty = params.penalty_bonus
        self._xg_blend = params.xg_blend
        self._use_penalties_order = params.use_penalties_order
        self._use_penalty_event = params.use_penalty_event
        self._p_penalty_param = params.p_penalty
        self._use_set_piece_orders = params.use_set_piece_orders
        self._set_piece_bonus = params.set_piece_bonus
        self._use_understat = params.use_understat
        self._position_prior = params.new_player_prior == "position"
        self.own_goal_weight = _DEFAULT_OWN_GOAL
        self.p_assist = _DEFAULT_P_ASSIST
        self.p_penalty = 0.0
        self.penalty_taker_keys: set[int] = set()
        self._fitted = False
        self._goal: dict[int, float] = {}
        self._assist: dict[int, float] = {}
        self._nineties: dict[int, float] = {}
        self._rated: set[int] = set()
        self._prior: dict[str, tuple[float, float]] = {}

    def fit(self, view: PITView) -> None:
        """Estimate blended rates and simulator knobs from ``view``."""
        self._fitted = True
        self._goal = {}
        self._assist = {}
        self.own_goal_weight = _DEFAULT_OWN_GOAL
        self.p_assist = _DEFAULT_P_ASSIST
        self.p_penalty = 0.0
        self.penalty_taker_keys = set()
        history = appearance_history(view)
        self._nineties = mean_nineties(history, self._window)
        fpl_goal, fpl_assist = _fpl_rates(history, self._window, self._shrinkage)
        xg_goal, xg_assist = _xg_rates(
            view,
            history,
            self._window,
            self._shrinkage,
            use_understat=self._use_understat,
        )
        takers = penalty_takers(
            view,
            history,
            use_penalties_order=self._use_penalties_order,
            miss_fallback=self._miss_fallback,
        )
        self.penalty_taker_keys = set(takers)
        if self._use_penalty_event:
            self.p_penalty = self._p_penalty_param
        set_takers: set[int] = (
            set_piece_takers(view) if self._use_set_piece_orders else set()
        )
        players = set(fpl_goal) | set(fpl_assist) | set(xg_goal) | set(xg_assist)
        for player in players:
            self._goal[player] = _blend_rate(
                fpl_goal.get(player), xg_goal.get(player), self._xg_blend
            )
            self._assist[player] = _blend_rate(
                fpl_assist.get(player), xg_assist.get(player), self._xg_blend
            )
            if player in takers and not self._use_penalty_event:
                self._goal[player] = self._goal.get(player, 0.0) + self._penalty
            if player in set_takers:
                self._goal[player] = self._goal.get(player, 0.0) + self._set_piece_bonus
        for player in set_takers - players:
            self._goal[player] = self._set_piece_bonus
        if self._use_penalty_event:
            for player in takers - players:
                self._goal.setdefault(player, 0.0)
        if not history.is_empty():
            self.own_goal_weight, self.p_assist = _sim_params(history)
        self._rated = players
        self._prior = {}
        if self._position_prior:
            self._prior = _position_priors(
                view,
                history,
                self._window,
                self._xg_blend,
                use_understat=self._use_understat,
            )
            if not self._use_penalty_event:
                for player in takers - players:
                    self._goal[player] = self._goal.get(player, 0.0) + self._penalty

    def predict(self, view: PITView, player_fixtures: pl.DataFrame) -> pl.DataFrame:
        """Team-relative weights for each player-fixture.

        Args:
            view: Deadline view. The current squad comes from here.
            player_fixtures: Columns ``player_key`` and ``fixture_id``.

        Returns:
            A frame matching ``InvolvementSchema``.

        Raises:
            RuntimeError: ``fit`` has not been called.
            ValueError: ``player_fixtures`` lacks a required column.
            MissingInvolvementRateError: ``new_player_prior: position`` and a
                player with no history has no position rate to take.
        """
        if not self._fitted:
            raise RuntimeError("fit the involvement model before predicting")
        missing = {"player_key", "fixture_id"} - set(player_fixtures.columns)
        if missing:
            raise ValueError(f"player_fixtures is missing {sorted(missing)}")
        asked = player_fixtures.select("player_key", "fixture_id").unique(
            maintain_order=True
        )
        if asked.is_empty():
            return validated_involvement(pl.DataFrame(schema=INVOLVEMENT_COLUMNS))
        teams = current_teams(view)
        frame = asked.join(
            teams, on="player_key", how="left", validate="m:1"
        ).with_columns(pl.col("team_key").fill_null(-pl.col("player_key")))
        keys = frame["player_key"]
        goal, assist = self._goal, self._assist
        if self._position_prior:
            goal, assist = self._rates_with_priors(view, keys.to_list())
        frame = frame.with_columns(
            keys.replace_strict(goal, default=0.0).alias("goal_rate"),
            keys.replace_strict(assist, default=0.0).alias("assist_rate"),
            keys.replace_strict(
                self._nineties, default=0.0, return_dtype=pl.Float64
            ).alias("nineties"),
        )
        frame = team_weights(frame)
        return validated_involvement(frame.select(list(INVOLVEMENT_COLUMNS)))

    def _rates_with_priors(
        self, view: PITView, asked: list[int]
    ) -> tuple[dict[int, float], dict[int, float]]:
        """Fitted rates plus the position rate for asked players without one.

        A player in ``_goal`` but not ``_rated`` holds only a taker bonus,
        which is added to his position rate.
        """
        goal, assist = dict(self._goal), dict(self._assist)
        unrated = sorted(set(asked) - self._rated)
        if not unrated or not self._prior:
            return goal, assist
        positions = _current_positions(view)
        missing = {
            player: positions.get(player)
            for player in unrated
            if positions.get(player) not in self._prior
        }
        if missing:
            raise MissingInvolvementRateError(
                f"involvement {self.spec.name!r} at {view.as_of}: no position "
                f"rate for {len(missing)} player(s) without history "
                f"(player_key: position in players) {missing}; positions with "
                f"a rate: {sorted(self._prior)}"
            )
        for player in unrated:
            goal_prior, assist_prior = self._prior[str(positions[player])]
            goal[player] = goal.get(player, 0.0) + goal_prior
            assist[player] = assist_prior
        return goal, assist


def _fpl_rates(
    history: pl.DataFrame, window: int, shrinkage: float
) -> tuple[dict[int, float], dict[int, float]]:
    if history.is_empty():
        return {}, {}
    prior = position_goal_assist_rates(history)
    recent = latest_rows(history, window)
    goal: dict[int, float] = {}
    assist: dict[int, float] = {}
    grouped = recent.group_by("player_key").agg(
        pl.col("position").last(),
        pl.col("goals_scored").sum(),
        pl.col("assists").sum(),
        pl.col("minutes").sum(),
    )
    for row in grouped.iter_rows(named=True):
        player = int(row["player_key"])
        position = row["position"] if row["position"] in POSITIONS else ""
        goal_prior, assist_prior = prior.get(position, (0.0, 0.0))
        nineties = float(row["minutes"]) / 90.0
        goal[player] = shrunk_rate(
            float(row["goals_scored"]), nineties, goal_prior, shrinkage
        )
        assist[player] = shrunk_rate(
            float(row["assists"]), nineties, assist_prior, shrinkage
        )
    return goal, assist


def _xg_rates(
    view: PITView,
    history: pl.DataFrame,
    window: int,
    shrinkage: float,
    *,
    use_understat: bool = True,
) -> tuple[dict[int, float], dict[int, float]]:
    """Prefer FPL-native Opta xG; fall back to Understat for gaps.

    ``use_understat=False`` skips the fallback without reading Understat.
    """
    fpl_goal, fpl_assist = _fpl_native_xg_rates(history, window, shrinkage)
    ust_goal, ust_assist = (
        _understat_xg_rates(view, history, window, shrinkage)
        if use_understat
        else ({}, {})
    )
    goal = {**ust_goal, **fpl_goal}
    assist = {**ust_assist, **fpl_assist}
    return goal, assist


def _fpl_native_xg_rates(
    history: pl.DataFrame, window: int, shrinkage: float
) -> tuple[dict[int, float], dict[int, float]]:
    keyed = _native_xg_rows(history, window)
    if keyed is None:
        return {}, {}
    prior = _xg_position_rates(keyed, "expected_goals", "expected_assists")
    goal: dict[int, float] = {}
    assist: dict[int, float] = {}
    grouped = keyed.group_by("player_key").agg(
        pl.col("position").last(),
        pl.col("expected_goals").sum().alias("xg"),
        pl.col("expected_assists").sum().alias("xa"),
        pl.col("minutes").sum(),
    )
    for row in grouped.iter_rows(named=True):
        player = int(row["player_key"])
        position = row["position"] if row["position"] in POSITIONS else ""
        goal_prior, assist_prior = prior.get(position, (0.0, 0.0))
        nineties = float(row["minutes"]) / 90.0
        goal[player] = shrunk_rate(float(row["xg"]), nineties, goal_prior, shrinkage)
        assist[player] = shrunk_rate(
            float(row["xa"]), nineties, assist_prior, shrinkage
        )
    return goal, assist


def _native_xg_rows(history: pl.DataFrame, window: int) -> pl.DataFrame | None:
    """Window rows carrying FPL-native xG or xA, nulls as 0; ``None`` if none."""
    if history.is_empty() or "expected_goals" not in history.columns:
        return None
    recent = latest_rows(history, window)
    has_xg = pl.col("expected_goals").is_not_null()
    has_xa = pl.col("expected_assists").is_not_null()
    with_xg = recent.filter(has_xg | has_xa)
    if with_xg.is_empty():
        return None
    return with_xg.with_columns(
        pl.col("expected_goals").fill_null(0.0),
        pl.col("expected_assists").fill_null(0.0),
    )


def _understat_xg_rates(
    view: PITView, history: pl.DataFrame, window: int, shrinkage: float
) -> tuple[dict[int, float], dict[int, float]]:
    """Understat xG/xA rates from the latest visible row per match entity."""
    keyed = _understat_rows(view, history)
    if keyed is None:
        return {}, {}
    prior = _xg_position_rates(keyed, "xg", "xa")
    recent = _latest_matches(keyed, window)
    goal: dict[int, float] = {}
    assist: dict[int, float] = {}
    grouped = recent.group_by("player_key").agg(
        pl.col("position").last(),
        pl.col("xg").sum(),
        pl.col("xa").sum(),
        pl.col("minutes").sum(),
    )
    for row in grouped.iter_rows(named=True):
        player = int(row["player_key"])
        position = row["position"] if row["position"] in POSITIONS else ""
        goal_prior, assist_prior = prior.get(position, (0.0, 0.0))
        nineties = float(row["minutes"]) / 90.0
        goal[player] = shrunk_rate(float(row["xg"]), nineties, goal_prior, shrinkage)
        assist[player] = shrunk_rate(
            float(row["xa"]), nineties, assist_prior, shrinkage
        )
    return goal, assist


def _understat_rows(view: PITView, history: pl.DataFrame) -> pl.DataFrame | None:
    """Visible Understat match rows with ``position``; ``None`` if none.

    A restaged or duplicated match row must not count twice (that would halve
    the shrinkage and the window), so only the last ``available_at`` copy of
    each ``_UNDERSTAT_MATCH_KEY`` is kept.
    """
    matches = (
        view.latest("understat_player_matches", _UNDERSTAT_MATCH_KEY)
        .filter(pl.col("player_key").is_not_null())
        .sort(_UNDERSTAT_MATCH_KEY)
        .collect()
    )
    if matches.is_empty():
        return None
    roster = (
        history.select("player_key", "position")
        if not history.is_empty()
        else pl.DataFrame(schema={"player_key": pl.Int64(), "position": pl.Utf8()})
    )
    if roster.is_empty():
        roster = (
            view.latest("players", ["season", "player_key"])
            .select("player_key", "position")
            .collect()
        )
    positions = (
        roster.sort("player_key")
        .unique(subset=["player_key"], keep="last")
        .select("player_key", "position")
    )
    return matches.with_columns(pl.col("player_key").cast(pl.Int64)).join(
        positions, on="player_key", how="left", validate="m:1"
    )


def _position_priors(
    view: PITView,
    history: pl.DataFrame,
    window: int,
    blend: float,
    *,
    use_understat: bool,
) -> dict[str, tuple[float, float]]:
    """Blended per-90 (goal, assist) rate by position, for no-history players.

    These are the rates the fitted players are shrunk toward: FPL goals and
    assists by position, blended (``_blend_rate``) with the xG position rate,
    FPL-native first and Understat for positions it lacks.
    """
    fpl = position_goal_assist_rates(history) if not history.is_empty() else {}
    xg: dict[str, tuple[float, float]] = {}
    understat = _understat_rows(view, history) if use_understat else None
    if understat is not None:
        xg = _xg_position_rates(understat, "xg", "xa")
    native = _native_xg_rows(history, window)
    if native is not None:
        xg |= _xg_position_rates(native, "expected_goals", "expected_assists")
    priors: dict[str, tuple[float, float]] = {}
    for position in sorted(set(fpl) | set(xg)):
        fpl_goal, fpl_assist = fpl.get(position, (None, None))
        xg_goal, xg_assist = xg.get(position, (None, None))
        priors[position] = (
            _blend_rate(fpl_goal, xg_goal, blend),
            _blend_rate(fpl_assist, xg_assist, blend),
        )
    return priors


def _current_positions(view: PITView) -> dict[int, str | None]:
    """Latest ``position`` per player at ``view``."""
    roster = (
        view.latest("players", ["season", "player_key"])
        .select("player_key", "position", "available_at", "season")
        .collect()
        .sort(["available_at", "season"])
        .unique(subset=["player_key"], keep="last")
    )
    return dict(zip(roster["player_key"], roster["position"], strict=True))


def _xg_position_rates(
    matches: pl.DataFrame, xg_col: str, xa_col: str
) -> dict[str, tuple[float, float]]:
    played = matches.filter(
        (pl.col("minutes") > 0) & pl.col("position").is_in(list(POSITIONS))
    )
    if played.is_empty():
        return {}
    totals = played.group_by("position").agg(
        pl.col(xg_col).sum().alias("xg"),
        pl.col(xa_col).sum().alias("xa"),
        (pl.col("minutes") / 90.0).sum().alias("nineties"),
    )
    rates: dict[str, tuple[float, float]] = {}
    for row in totals.iter_rows(named=True):
        nineties = float(row["nineties"])
        rates[str(row["position"])] = (
            float(row["xg"]) / nineties,
            float(row["xa"]) / nineties,
        )
    return rates


def _latest_matches(matches: pl.DataFrame, window: int) -> pl.DataFrame:
    ranked = matches.sort(["player_key", "available_at", "match_id"]).with_columns(
        pl.col("player_key").cum_count().over("player_key").cast(pl.Int64).alias("_i"),
        pl.len().over("player_key").cast(pl.Int64).alias("_n"),
    )
    return ranked.filter(pl.col("_i") > pl.col("_n") - window).drop("_i", "_n")


def _blend_rate(fpl: float | None, understat: float | None, blend: float) -> float:
    if fpl is not None and understat is not None:
        return blend * understat + (1.0 - blend) * fpl
    if understat is not None:
        return understat
    if fpl is not None:
        return fpl
    return 0.0


def _sim_params(history: pl.DataFrame) -> tuple[float, float]:
    goals = float(history["goals_scored"].sum())
    assists = float(history["assists"].sum())
    own = float(history["own_goals"].sum())
    if goals > 0:
        p_assist = min(1.0, max(0.0, assists / goals))
    else:
        p_assist = _DEFAULT_P_ASSIST
    total = goals + own
    if total > 0 and own < total:
        rate = own / total
        own_goal_weight = rate / (1.0 - rate)
    elif total > 0:
        own_goal_weight = 1.0
    else:
        own_goal_weight = _DEFAULT_OWN_GOAL
    return own_goal_weight, p_assist


class InvolvementXgV2(InvolvementXg):
    """``InvolvementXg`` with the penalty-miss fallback scoped to unordered teams.

    Identical to v1 except ``penalty_miss_fallback`` (default
    ``"unordered_teams"``): a visible ``penalties_missed`` only makes a player a
    penalty taker when his team-season has no ``penalties_order`` data, which
    in practice means vaastav seasons. v1 also gave the bonus to listed
    non-takers in live seasons (#612). A new kind keeps every released v1
    spec's ``spec_hash`` unchanged.
    """

    can_read: ClassVar[frozenset[str]] = InvolvementXg.can_read
    must_read: ClassVar[frozenset[str]] = frozenset()

    _params_model: ClassVar[type[InvolvementXgParams]] = InvolvementXgV2Params


register_component("involvement_xg")(InvolvementXg)
register_component("involvement_xg_v2")(InvolvementXgV2)

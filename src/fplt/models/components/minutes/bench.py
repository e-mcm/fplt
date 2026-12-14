"""Minutes with an explicit bench-appearance model (A2c).

``empirical_minutes_v2`` sets ``P(sub) = rate_sub · gate · (1 − P(start))``
where ``rate_sub`` is the share of *all* available games a player came off
the bench. That share already contains the not-starting probability, so the
cameo mass is discounted twice: a player who starts half his games and comes
on in 30% gets ``P(sub) = 0.15`` instead of ``0.30``. The 2025-26 backtest
shows exactly that pattern: P(played) is too low for every outfield
position, worst in the middle xPts deciles where rotation players live, and
32% of appearances are cameos.

``bench_minutes`` keeps every v2 piece (start / 60+ logistics, availability
gate, soft squad, histograms) and replaces that line with an explicit
conditional model:

* ``q = P(sub appearance | available, not starting)``: the player's bench
  appearances over his last ``bench_window`` available non-starts, shrunk
  toward the position rate with ``bench_shrinkage`` pseudo-games.
* ``P(sub) = gate · (1 − P(start | available)) · q``.
* Team context: each team-fixture's expected bench appearances
  ``Σ P(sub)`` are softly projected toward that team's recent bench
  appearances per match (manager substitution pattern; squad depth shares
  that budget) with ``sub_budget_strength``. The projection only runs on
  full-squad calls (at least ``target_starters`` players), so a partial
  call for a few players is left alone.
"""

from __future__ import annotations

from typing import ClassVar, cast

import numpy as np
import polars as pl

from fplt.data.club_spells import with_club_at_fixture
from fplt.data.pit import PITView
from fplt.models.component_params import (
    BenchMinutesParams,
    EmpiricalMinutesV2Params,
    parse_component_params,
)
from fplt.models.components.minutes.empirical_v2 import EmpiricalMinutesV2
from fplt.models.spec import ModelSpec, register_component

_FALLBACK_Q = 0.3
_FALLBACK_TEAM_SUBS = 4.0


class BenchMinutes(EmpiricalMinutesV2):
    """``empirical_minutes_v2`` with P(sub | not start) modelled explicitly.

    See the module docstring. All v2 params apply unchanged, including
    ``club_as_of_match`` (default false; true counts cameos for the club at
    that match). The extra params are ``bench_window``, ``bench_shrinkage``,
    ``team_sub_window`` and ``sub_budget_strength``.
    """

    can_read: ClassVar[frozenset[str]] = EmpiricalMinutesV2.can_read
    must_read: ClassVar[frozenset[str]] = frozenset()

    _params_model: ClassVar[type[EmpiricalMinutesV2Params]] = BenchMinutesParams

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        params = parse_component_params(BenchMinutesParams, spec.params)
        self._bench_window = params.bench_window
        self._bench_shrinkage = params.bench_shrinkage
        self._team_window = params.team_sub_window
        self._budget_strength = params.sub_budget_strength
        self._bench_rate: dict[int, float] = {}
        self._bench_position: dict[str, float] = {}
        self._bench_global = _FALLBACK_Q
        self._team_subs: dict[int, float] = {}
        self._league_subs = _FALLBACK_TEAM_SUBS

    def fit(self, view: PITView) -> None:
        """Fit v2, then the bench rates and team bench budgets."""
        self._bench_rate = {}
        self._bench_position = {}
        self._bench_global = _FALLBACK_Q
        self._team_subs = {}
        self._league_subs = _FALLBACK_TEAM_SUBS
        super().fit(view)

    def _fit_bench(self, view: PITView, tagged: pl.DataFrame) -> None:
        available = (
            tagged.filter(~pl.col("is_absence"))
            if "is_absence" in tagged.columns
            else tagged
        )
        nonstart = (
            available.filter(pl.col("starts") == 0)
            .sort(["season", "gw", "fixture_id"])
            .with_columns((pl.col("minutes") > 0).cast(pl.Float64).alias("_sub"))
        )
        if not nonstart.is_empty():
            self._fit_bench_rates(nonstart)
        self._fit_team_budgets(view, available)

    def _fit_bench_rates(self, nonstart: pl.DataFrame) -> None:
        self._bench_global = float(nonstart["_sub"].to_numpy().mean())
        positioned = nonstart.with_columns(
            pl.col("player_key")
            .replace_strict(self._position, default="UNK", return_dtype=pl.Utf8)
            .alias("_position")
        )
        for row in (
            positioned.group_by("_position")
            .agg(pl.col("_sub").mean())
            .iter_rows(named=True)
        ):
            self._bench_position[str(row["_position"])] = float(row["_sub"])
        recent = (
            positioned.reverse()
            .group_by("player_key", maintain_order=True)
            .head(self._bench_window)
            .group_by("player_key")
            .agg(
                pl.col("_sub").sum(),
                pl.len().alias("_n"),
                pl.col("_position").first(),
            )
        )
        k = self._bench_shrinkage
        for row in recent.iter_rows(named=True):
            prior = self._bench_position.get(str(row["_position"]), self._bench_global)
            n = float(row["_n"])
            self._bench_rate[int(row["player_key"])] = (
                float(row["_sub"]) + k * prior
            ) / (n + k)

    def _fit_team_budgets(self, view: PITView, available: pl.DataFrame) -> None:
        """Count cameos per team-match.

        ``club_as_of_match=False`` (released) joins the latest ``players``
        club, so a mover's earlier cameos land in his new club's budget.
        ``True`` uses the club at each fixture and drops a row whose club
        cannot be proven.
        """
        if self._club_as_of_match:
            if "team_key" in available.columns:
                available = available.drop("team_key")
            labelled = with_club_at_fixture(view, available).filter(
                pl.col("team_key").is_not_null()
            )
        else:
            teams = (
                view.latest("players", ["season", "player_key"])
                .select("season", "player_key", "team_key")
                .collect()
            )
            labelled = available.join(
                teams, on=["season", "player_key"], how="inner", validate="m:1"
            )
        per_match = (
            labelled.with_columns(
                ((pl.col("starts") == 0) & (pl.col("minutes") > 0))
                .cast(pl.Float64)
                .alias("_sub")
            )
            .group_by("season", "gw", "fixture_id", "team_key", maintain_order=True)
            .agg(pl.col("_sub").sum())
            .sort(["season", "gw", "fixture_id"])
        )
        if per_match.is_empty():
            return
        self._league_subs = float(per_match["_sub"].to_numpy().mean())
        recent = (
            per_match.reverse()
            .group_by("team_key", maintain_order=True)
            .head(self._team_window)
            .group_by("team_key")
            .agg(pl.col("_sub").mean())
        )
        self._team_subs = {
            int(row["team_key"]): float(row["_sub"])
            for row in recent.iter_rows(named=True)
        }

    def _sub_probability(
        self,
        player: int,
        position: str,
        *,
        base_sub: float,
        blended: float,
        start: float,
        gate: float,
    ) -> float:
        del base_sub, blended
        q = self._bench_rate.get(
            player, self._bench_position.get(position, self._bench_global)
        )
        return gate * max(0.0, 1.0 - start) * q

    def _project_subs(
        self, context: pl.DataFrame, p_start: np.ndarray, p_sub: np.ndarray
    ) -> np.ndarray:
        if self._budget_strength <= 0 or context.is_empty():
            return p_sub
        adjusted = p_sub.copy()
        groups: dict[tuple[object, object], list[int]] = {}
        keys = zip(
            context["fixture_id"].to_list(), context["team_key"].to_list(), strict=True
        )
        for index, key in enumerate(keys):
            groups.setdefault(key, []).append(index)
        for (_fixture, team), indexes in groups.items():
            current = float(adjusted[indexes].sum())
            if len(indexes) < self._target_starters or current <= 0:
                continue
            target = self._team_subs.get(cast(int, team), self._league_subs)
            scale = (target / current) ** self._budget_strength
            room = np.maximum(0.0, 1.0 - p_start[indexes])
            adjusted[indexes] = np.minimum(adjusted[indexes] * scale, room)
        return adjusted


register_component("bench_minutes")(BenchMinutes)

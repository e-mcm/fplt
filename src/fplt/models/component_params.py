"""Typed pydantic params for registered component kinds.

Each component kind has a ``BaseModel`` with ``extra="forbid"`` so unknown
keys fail loudly and defaults are explicit (data-model step 2b / rollout B3).

Adding a param to an existing kind (spec_hash v2, B3a): give it a default that
keeps today's behaviour, add it to ``LEGACY_GET_DEFAULTS``, and do NOT add it
to ``HASH_BASELINE_FIELDS``. Released hashes stay put and no new kind is
needed; only specs that set the param to a non-default value hash differently.
Changing an existing param's default or meaning bumps the kind in
``PARAM_SCHEMA_VERSIONS`` instead.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# Pin of today's ``spec.params.get("…", default)`` values before typing.
# Changing a field default here (or on the model) must update this map in the
# same PR so the default-equality tests stay intentional.
# Dixon–Coles ``use_closing_proxy`` is the *resolved* empty-params value
# (``market_1x2_strength`` default 0 → proxy False).
LEGACY_GET_DEFAULTS: dict[str, dict[str, Any]] = {
    "involvement_shares": {
        "window": 10,
        "shrinkage": 5.0,
        "penalty_bonus": 0.3,
        "use_penalties_order": True,
        "use_penalty_event": False,
        "p_penalty": 0.12,
        "use_set_piece_orders": False,
        "set_piece_bonus": 0.1,
    },
    "involvement_xg": {
        "window": 10,
        "shrinkage": 5.0,
        "penalty_bonus": 0.3,
        "xg_blend": 0.7,
        "use_penalties_order": True,
        "use_penalty_event": False,
        "p_penalty": 0.12,
        "use_set_piece_orders": False,
        "set_piece_bonus": 0.1,
        "use_understat": True,
        "new_player_prior": "zero",
    },
    "involvement_xg_gamma": {
        "window": 10,
        "shrinkage": 5.0,
        "penalty_bonus": 0.3,
        "xg_blend": 0.7,
        "use_penalties_order": True,
        "use_penalty_event": False,
        "p_penalty": 0.12,
        "use_set_piece_orders": False,
        "set_piece_bonus": 0.1,
        "rate_shape_scale": 1.0,
        "rate_min_shape": 1.0,
        "use_understat": True,
        "new_player_prior": "zero",
    },
    "involvement_xg_v2": {
        "window": 10,
        "shrinkage": 5.0,
        "penalty_bonus": 0.3,
        "xg_blend": 0.7,
        "use_penalties_order": True,
        "use_penalty_event": False,
        "p_penalty": 0.12,
        "use_set_piece_orders": False,
        "set_piece_bonus": 0.1,
        "penalty_miss_fallback": "unordered_teams",
        "use_understat": True,
        "new_player_prior": "zero",
    },
    "empirical_minutes": {
        "window": 5,
        "shrinkage": 5.0,
        "doubtful_chance": 0.5,
        "use_injury_overlay": False,
        "use_availability_gate": True,
        "availability_recovery_games": 3.0,
    },
    "empirical_minutes_v2": {
        "windows": [3, 5, 10],
        "shrinkage": 5.0,
        "doubtful_chance": 0.5,
        "soft_squad": True,
        "target_starters": 11.0,
        "soft_squad_strength": 0.5,
        "logistic_blend": 0.5,
        "l2": 1.0,
        "return_ramp_games": 2.0,
        "availability_recovery_games": 3.0,
        "use_injury_overlay": False,
        "use_availability_gate": True,
        "calibrate_chance_flags": True,
        "chance_cal_min_count": 20,
        "predicted_xi": False,
        "predicted_xi_window_hours": 72.0,
        "predicted_xi_strength": 0.75,
        "play_gate_mode": "absolute",
        "drop_stale_this_round": False,
        "use_competition_fixtures": True,
        "club_as_of_match": False,
    },
    "empirical_minutes_v3": {
        "windows": [3, 5, 10],
        "shrinkage": 5.0,
        "doubtful_chance": 0.5,
        "soft_squad": True,
        "target_starters": 11.0,
        "soft_squad_strength": 0.5,
        "logistic_blend": 0.5,
        "l2": 1.0,
        "return_ramp_games": 2.0,
        "availability_recovery_games": 3.0,
        "use_injury_overlay": False,
        "use_availability_gate": True,
        "calibrate_chance_flags": True,
        "chance_cal_min_count": 20,
        "predicted_xi": False,
        "predicted_xi_window_hours": 72.0,
        "predicted_xi_strength": 0.75,
        "play_gate_mode": "absolute",
        "drop_stale_this_round": False,
        "use_competition_fixtures": True,
        "club_as_of_match": False,
    },
    "bench_minutes": {
        "windows": [3, 5, 10],
        "shrinkage": 5.0,
        "doubtful_chance": 0.5,
        "soft_squad": True,
        "target_starters": 11.0,
        "soft_squad_strength": 0.5,
        "logistic_blend": 0.5,
        "l2": 1.0,
        "return_ramp_games": 2.0,
        "availability_recovery_games": 3.0,
        "use_injury_overlay": False,
        "use_availability_gate": True,
        "calibrate_chance_flags": True,
        "chance_cal_min_count": 20,
        "predicted_xi": False,
        "predicted_xi_window_hours": 72.0,
        "predicted_xi_strength": 0.75,
        "play_gate_mode": "absolute",
        "drop_stale_this_round": False,
        "bench_window": 10,
        "bench_shrinkage": 5.0,
        "team_sub_window": 10,
        "sub_budget_strength": 0.5,
        "use_competition_fixtures": True,
        "club_as_of_match": False,
    },
    "isotonic_minutes": {
        "calibration_seasons": 1,
        "calibration_every": 4,
        "min_count": 500,
        "calibrate_played": True,
        "calibrate_60": True,
    },
    "lgbm_minutes": {
        "num_boost_round": 100,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_history": 1,
        "apply_availability_gate": False,
    },
    "other_player": {
        "window": 10,
        "shrinkage": 5.0,
        "bps_bonus_weight": 0.5,
        "use_defensive_contribution": True,
        "defcon_mode": "mean",
        "defcon_bucket_minutes": None,
        "defcon_minutes_source": "fixed",
    },
    "other_match_conditioned": {
        "window": 10,
        "shrinkage": 5.0,
        "bps_bonus_weight": 0.5,
        "use_defensive_contribution": True,
        "defcon_mode": "mean",
        "defcon_bucket_minutes": None,
        "defcon_minutes_source": "fixed",
        "match_shrinkage": 20.0,
        "club_as_of_match": False,
        "centre_offsets": False,
    },
    "other_priors": {},
    "dixon_coles": {
        "xi": 0.0,
        "home_advantage": 1.0,
        "rho": 0.0,
        "fit_rho": False,
        "fit_home_advantage": False,
        "new_team_prior_strength": 0.0,
        "promoted_prior_strength": 0.0,
        "market_prior_strength": 0.0,
        "market_1x2_strength": 0.0,
        "market_cs_strength": 0.0,
        "rest_coef": 0.0,
        "congestion_coef": 0.0,
        "form_window": 0,
        "form_strength": 0.0,
        "market_prior_source": None,
        "use_closing_proxy": False,
    },
    "dixon_coles_twoscale": {
        "xi": 0.0,
        "home_advantage": 1.0,
        "rho": 0.0,
        "fit_rho": False,
        "fit_home_advantage": False,
        "new_team_prior_strength": 0.0,
        "promoted_prior_strength": 0.0,
        "market_prior_strength": 0.0,
        "market_1x2_strength": 0.0,
        "market_cs_strength": 0.0,
        "rest_coef": 0.0,
        "congestion_coef": 0.0,
        "form_window": 0,
        "form_strength": 0.0,
        "market_prior_source": None,
        "use_closing_proxy": False,
        "xi_team": 0.0,
        "xi_global": 0.0,
        "long_prior_strength": 3.0,
    },
    "poisson_score": {
        "xi": 0.0,
        "home_advantage": 1.0,
        "rho": 0.0,
        "fit_rho": False,
        "fit_home_advantage": False,
        "new_team_prior_strength": 0.0,
        "promoted_prior_strength": 0.0,
        "market_prior_strength": 0.0,
        "market_1x2_strength": 0.0,
        "market_cs_strength": 0.0,
        "rest_coef": 0.0,
        "congestion_coef": 0.0,
        "form_window": 0,
        "form_strength": 0.0,
        "market_prior_source": None,
        "use_closing_proxy": False,
    },
    "odds_1x2": {
        "use_closing_proxy": True,
        "fallback_p_home": 1.0 / 3.0,
        "fallback_p_draw": 1.0 / 3.0,
        "fallback_p_away": 1.0 / 3.0,
    },
    "odds_poisson": {
        "use_closing_proxy": True,
        "use_over_under": True,
        "fallback_lambda_home": 1.35,
        "fallback_lambda_away": 1.1,
    },
}


class InvolvementSharesParams(BaseModel):
    """Params for ``involvement_shares``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    window: int = Field(default=10, ge=1)
    shrinkage: float = Field(default=5.0, ge=0.0)
    penalty_bonus: float = Field(default=0.3, ge=0.0)
    use_penalties_order: bool = True
    use_penalty_event: bool = False
    p_penalty: float = Field(default=0.12, ge=0.0, le=1.0)
    use_set_piece_orders: bool = False
    set_piece_bonus: float = Field(default=0.1, ge=0.0)


class InvolvementXgParams(BaseModel):
    """Params for ``involvement_xg``.

    ``use_understat: false`` skips the Understat gap fill, so the component
    never reads ``understat_player_matches`` (design §5.2, F6: production
    specs read only what the live build has). With that table empty, as it
    is in every curated build, the rates are the same either way.

    ``new_player_prior`` sets the rate of a player with no visible appearance
    row (a new signing, a promoted club's player). ``"zero"`` (default,
    released behaviour) gives him 0 goals and assists per 90. ``"position"``
    gives him his position's per-90 rate, the value ``shrinkage`` pulls every
    player toward and so what a player with no minutes already gets.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    window: int = Field(default=10, ge=1)
    shrinkage: float = Field(default=5.0, ge=0.0)
    penalty_bonus: float = Field(default=0.3, ge=0.0)
    xg_blend: float = Field(default=0.7, ge=0.0, le=1.0)
    use_penalties_order: bool = True
    use_penalty_event: bool = False
    p_penalty: float = Field(default=0.12, ge=0.0, le=1.0)
    use_set_piece_orders: bool = False
    set_piece_bonus: float = Field(default=0.1, ge=0.0)
    use_understat: bool = True
    new_player_prior: Literal["zero", "position"] = "zero"


class InvolvementXgGammaParams(InvolvementXgParams):
    """Params for ``involvement_xg_gamma`` (A3b): v1 plus Gamma rate uncertainty.

    ``rate_shape_scale`` multiplies the Gamma–Poisson posterior shape
    (rate · (window 90s + shrinkage)); ``rate_min_shape`` floors it.
    """

    rate_shape_scale: float = Field(default=1.0, gt=0.0)
    rate_min_shape: float = Field(default=1.0, gt=0.0)


class InvolvementXgV2Params(InvolvementXgParams):
    """Params for ``involvement_xg_v2``: v1 plus a scoped penalty-miss fallback.

    ``penalty_miss_fallback`` defaults to ``"unordered_teams"``: the
    ``penalties_missed`` fallback only applies on team-seasons with no
    ``penalties_order`` data (vaastav), not to listed non-takers (#612).
    """

    penalty_miss_fallback: Literal["any_null", "unordered_teams"] = "unordered_teams"


class EmpiricalMinutesParams(BaseModel):
    """Params for ``empirical_minutes``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    window: int = Field(default=5, ge=1)
    shrinkage: float = Field(default=5.0, ge=0.0)
    doubtful_chance: float = Field(default=0.5, ge=0.0, le=1.0)
    use_injury_overlay: bool = False
    use_availability_gate: bool = True
    availability_recovery_games: float = Field(default=3.0, ge=0.0)


class EmpiricalMinutesV2Params(BaseModel):
    """Params for ``empirical_minutes_v2``.

    ``play_gate_mode`` (``absolute`` default = released behaviour;
    ``relative`` = calibrated play gate as a ratio to the unflagged play
    rate) and ``drop_stale_this_round`` (status ``a`` with this-round chance
    0 falls back to next-round chance) only matter with
    ``calibrate_chance_flags`` / the availability gate; see
    ``fplt.models.components.minutes.calibrate``.

    ``use_competition_fixtures: false`` computes rest and congestion from PL
    kickoffs only and never reads ``competition_fixtures`` (design §5.2, F6).
    With that table empty, as it is in every curated build, the features are
    the same either way.

    ``club_as_of_match`` (default false, the released rows) joins each past
    appearance to the player's latest club. True uses the club at that
    fixture's kickoff (``with_club_at_fixture``) for the logistic context
    rows and, on ``bench_minutes``, for the team bench budgets. A row whose
    club cannot be proven is dropped, never filled from the latest club.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    windows: list[int] = Field(default_factory=lambda: [3, 5, 10])
    shrinkage: float = Field(default=5.0, ge=0.0)
    doubtful_chance: float = Field(default=0.5, ge=0.0, le=1.0)
    soft_squad: bool = True
    target_starters: float = Field(default=11.0, gt=0.0)
    soft_squad_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    logistic_blend: float = Field(default=0.5, ge=0.0, le=1.0)
    l2: float = Field(default=1.0, ge=0.0)
    return_ramp_games: float = Field(default=2.0, ge=0.0)
    availability_recovery_games: float = Field(default=3.0, ge=0.0)
    use_injury_overlay: bool = False
    use_availability_gate: bool = True
    calibrate_chance_flags: bool = True
    chance_cal_min_count: int = Field(default=20, ge=1)
    predicted_xi: bool = False
    predicted_xi_window_hours: float = Field(default=72.0, ge=0.0)
    predicted_xi_strength: float = Field(default=0.75, ge=0.0, le=1.0)
    play_gate_mode: Literal["absolute", "relative"] = "absolute"
    drop_stale_this_round: bool = False
    use_competition_fixtures: bool = True
    club_as_of_match: bool = False


class BenchMinutesParams(EmpiricalMinutesV2Params):
    """Params for ``bench_minutes`` (A2c): v2 plus the bench-appearance model.

    ``bench_window`` recent available non-starts and ``bench_shrinkage``
    pseudo-games toward the position rate give P(sub | not start);
    ``team_sub_window`` recent matches give each team's bench budget, and
    ``sub_budget_strength`` (0 = off) projects expected bench appearances
    toward it.
    """

    bench_window: int = Field(default=10, ge=1)
    bench_shrinkage: float = Field(default=5.0, ge=0.0)
    team_sub_window: int = Field(default=10, ge=1)
    sub_budget_strength: float = Field(default=0.5, ge=0.0, le=1.0)


class IsotonicMinutesParams(BaseModel):
    """Params for ``isotonic_minutes`` (A2b recalibration wrapper).

    ``calibration_seasons`` prior complete seasons are used; inside each, the
    wrapped ``components.base`` is refit at every ``calibration_every``-th GW
    deadline. With fewer than ``min_count`` calibration rows the wrapper is
    the identity. ``calibrate_played`` / ``calibrate_60`` switch each map.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    calibration_seasons: int = Field(default=1, ge=1)
    calibration_every: int = Field(default=4, ge=1, le=38)
    min_count: int = Field(default=500, ge=1)
    calibrate_played: bool = True
    calibrate_60: bool = True


class LGBMMinutesParams(BaseModel):
    """Params for ``lgbm_minutes``: LightGBM P(played) / P(≥60) heads.

    The same booster settings as ``lgbm_direct`` (defaults are
    ``lgbm_probs_v2``'s), shared by both binary heads. The wrapped
    ``components.base`` minutes component supplies the within-bucket shape,
    and its probabilities for players with fewer than ``min_history`` visible
    appearances (0 = always use the heads). ``apply_availability_gate``
    multiplies both head probabilities by the base's FPL availability gate
    (``availability_gates``: calibrated status / chance, injury overlay,
    recovery), so a doubtful flag still counts; the heads never see flags.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    num_boost_round: int = Field(default=100, ge=1)
    learning_rate: float = Field(default=0.05, gt=0.0)
    num_leaves: int = Field(default=63, ge=2)
    min_child_samples: int = Field(default=20, ge=1)
    feature_fraction: float = Field(default=0.8, gt=0.0, le=1.0)
    bagging_fraction: float = Field(default=0.8, gt=0.0, le=1.0)
    bagging_freq: int = Field(default=5, ge=0)
    min_history: int = Field(default=1, ge=0)
    apply_availability_gate: bool = False


class TabICLParams(BaseModel):
    """Params for the TabICL runner (``tabicl_direct``, ``tabicl_minutes``).

    TabICL is an in-context tabular foundation model: the training rows are
    its context, so there are no hyperparameters to fit. ``max_context_rows``
    keeps the most recent rows by kickoff (CPU cost grows with the context).
    ``n_estimators`` is TabICL's own ensemble of feature / class shuffles.
    ``checkpoint`` names the pre-trained weights file. ``command`` replaces
    the runner command (tests use a stub runner).
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    checkpoint: str = Field(min_length=1)
    max_context_rows: int = Field(default=20_000, ge=1)
    n_estimators: int = Field(default=4, ge=1)
    timeout_seconds: int = Field(default=1800, ge=1)
    command: list[str] | None = None


class TabICLMinutesParams(TabICLParams):
    """Params for ``tabicl_minutes``: TabICL in ``lgbm_minutes``'s head slot.

    ``min_history`` and ``apply_availability_gate`` mean what they mean for
    ``LGBMMinutesParams``.
    """

    min_history: int = Field(default=1, ge=0)
    apply_availability_gate: bool = False


class OtherPlayerParams(BaseModel):
    """Params for ``other_player``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    window: int = Field(default=10, ge=1)
    shrinkage: float = Field(default=5.0, ge=0.0)
    bps_bonus_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    use_defensive_contribution: bool = True
    defcon_mode: Literal["mean", "rate"] = "mean"
    defcon_bucket_minutes: dict[str, float] | None = None
    # ``empirical``: per position × bucket mean minutes of the PIT training
    # appearances drive the rate model's λ; ``defcon_bucket_minutes`` (or the
    # 0 / 45 / 75 defaults) is the fallback for an empty cell (model review A6).
    defcon_minutes_source: Literal["fixed", "empirical"] = "fixed"


class OtherMatchConditionedParams(OtherPlayerParams):
    """Params for ``other_match_conditioned`` (includes other_player fields).

    ``club_as_of_match`` (default false, the released rows) reads ``team_goals``
    from the player's latest club. True uses the club at that fixture's
    kickoff (``with_club_at_fixture``) and drops a row whose club cannot be
    proven, never the latest club.

    ``centre_offsets`` (default false, the released behaviour) adds the match
    offsets as fitted: they average to zero over a position, not over a player.
    True subtracts each player's mean offset over the sims of a minutes bucket,
    so his expected other points stay the ``other_player`` baseline and only
    their spread depends on the match (``fplt.models.simulation``).
    """

    match_shrinkage: float = Field(default=20.0, ge=0.0)
    club_as_of_match: bool = False
    centre_offsets: bool = False


class OtherPriorsParams(BaseModel):
    """Params for ``other_priors`` (no hyperparameters today)."""

    model_config = ConfigDict(extra="forbid", strict=True)


class DixonColesParams(BaseModel):
    """Params for ``dixon_coles`` / ``poisson_score``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    xi: float = 0.0
    home_advantage: float = 1.0
    rho: float = 0.0
    fit_rho: bool = False
    fit_home_advantage: bool = False
    new_team_prior_strength: float = 0.0
    promoted_prior_strength: float = 0.0
    market_prior_strength: float = Field(default=0.0, ge=0.0)
    market_1x2_strength: float = Field(default=0.0, ge=0.0)
    market_cs_strength: float = Field(default=0.0, ge=0.0)
    rest_coef: float = Field(default=0.0, ge=0.0)
    congestion_coef: float = Field(default=0.0, ge=0.0)
    form_window: int = Field(default=0, ge=0)
    form_strength: float = Field(default=0.0, ge=0.0)
    market_prior_source: str | None = None
    # None means "derive from market_1x2_strength > 0" (legacy ``.get`` default).
    use_closing_proxy: bool | None = None

    @field_validator("market_prior_source", mode="before")
    @classmethod
    def _normalize_market_source(cls, value: object) -> object:
        """Treat empty string as absent; only ``history`` is allowed."""
        if value is None or value == "":
            return None
        if value != "history":
            raise ValueError(
                f"market_prior_source must be absent or 'history', got {value!r}"
            )
        return value


class DixonColesTwoScaleParams(DixonColesParams):
    """Params for ``dixon_coles_twoscale``.

    Adds two decay rates and a long-memory prior to the ``dixon_coles`` params.
    ``xi_global`` weights the fit of home advantage, ρ and the long ratings;
    ``xi_team`` weights the attack / defence refit, which is penalised toward
    the long ratings with ``long_prior_strength`` pseudo-matches. The single
    ``xi`` is not used here (leave it at 0); ``market_prior_source`` is not
    supported.
    """

    xi_team: float = Field(default=0.0, ge=0.0)
    xi_global: float = Field(default=0.0, ge=0.0)
    long_prior_strength: float = Field(default=3.0, ge=0.0)

    @field_validator("xi")
    @classmethod
    def _xi_unused(cls, value: float) -> float:
        """Reject the single-scale ``xi``: use ``xi_team`` / ``xi_global``."""
        if value != 0.0:
            raise ValueError("xi is not used by dixon_coles_twoscale; set xi_team")
        return value

    @field_validator("market_prior_source")
    @classmethod
    def _no_history_prior(cls, value: str | None) -> str | None:
        """Reject ``market_prior_source`` (history prior is single-scale only)."""
        if value is not None:
            raise ValueError("market_prior_source is unsupported for twoscale")
        return value


class Odds1X2Params(BaseModel):
    """Params for ``odds_1x2``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    use_closing_proxy: bool = True
    fallback_p_home: float = 1.0 / 3.0
    fallback_p_draw: float = 1.0 / 3.0
    fallback_p_away: float = 1.0 / 3.0


class OddsPoissonParams(BaseModel):
    """Params for ``odds_poisson``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    use_closing_proxy: bool = True
    use_over_under: bool = True
    fallback_lambda_home: float = 1.35
    fallback_lambda_away: float = 1.1


PARAMS_BY_KIND: dict[str, type[BaseModel]] = {
    "involvement_shares": InvolvementSharesParams,
    "involvement_xg": InvolvementXgParams,
    "involvement_xg_v2": InvolvementXgV2Params,
    "involvement_xg_gamma": InvolvementXgGammaParams,
    "empirical_minutes": EmpiricalMinutesParams,
    "empirical_minutes_v2": EmpiricalMinutesV2Params,
    # v3 (#609) only changes the logistic training-row order; same params.
    "empirical_minutes_v3": EmpiricalMinutesV2Params,
    "bench_minutes": BenchMinutesParams,
    "isotonic_minutes": IsotonicMinutesParams,
    "lgbm_minutes": LGBMMinutesParams,
    "other_player": OtherPlayerParams,
    "other_match_conditioned": OtherMatchConditionedParams,
    "other_priors": OtherPriorsParams,
    "dixon_coles": DixonColesParams,
    "dixon_coles_twoscale": DixonColesTwoScaleParams,
    "poisson_score": DixonColesParams,
    "odds_1x2": Odds1X2Params,
    "odds_poisson": OddsPoissonParams,
}


_DC_KINDS = frozenset({"dixon_coles", "poisson_score", "dixon_coles_twoscale"})


# spec_hash v2 (B3a). Fields each kind's params model had when hash v2 was
# introduced. ``resolved_spec_payload`` always writes these (filled with their
# defaults, as hash v1 did), so every locked hash reproduces. A field added to a
# params model later is NOT listed here: it enters the hash only when a spec
# sets it to a non-default value. So a new param whose default keeps today's
# behaviour ("default-off") needs neither a new kind nor a lock change.
# Never add a field to this map; a kind registered after hash v2 has no entry
# and hashes only its non-default params.
_INVOLVEMENT_BASELINE = (
    "window",
    "shrinkage",
    "penalty_bonus",
    "use_penalties_order",
    "use_penalty_event",
    "p_penalty",
    "use_set_piece_orders",
    "set_piece_bonus",
)
_MINUTES_V2_BASELINE = (
    "windows",
    "shrinkage",
    "doubtful_chance",
    "soft_squad",
    "target_starters",
    "soft_squad_strength",
    "logistic_blend",
    "l2",
    "return_ramp_games",
    "availability_recovery_games",
    "use_injury_overlay",
    "use_availability_gate",
    "calibrate_chance_flags",
    "chance_cal_min_count",
    "predicted_xi",
    "predicted_xi_window_hours",
    "predicted_xi_strength",
)
_OTHER_BASELINE = (
    "window",
    "shrinkage",
    "bps_bonus_weight",
    "use_defensive_contribution",
    "defcon_mode",
    "defcon_bucket_minutes",
)
_DC_BASELINE = (
    "xi",
    "home_advantage",
    "rho",
    "fit_rho",
    "fit_home_advantage",
    "new_team_prior_strength",
    "promoted_prior_strength",
    "market_prior_strength",
    "market_1x2_strength",
    "market_cs_strength",
    "rest_coef",
    "congestion_coef",
    "form_window",
    "form_strength",
    "market_prior_source",
    "use_closing_proxy",
)
HASH_BASELINE_FIELDS: dict[str, frozenset[str]] = {
    "involvement_shares": frozenset(_INVOLVEMENT_BASELINE),
    "involvement_xg": frozenset((*_INVOLVEMENT_BASELINE, "xg_blend")),
    "involvement_xg_v2": frozenset(
        (*_INVOLVEMENT_BASELINE, "xg_blend", "penalty_miss_fallback")
    ),
    "empirical_minutes": frozenset(
        (
            "window",
            "shrinkage",
            "doubtful_chance",
            "use_injury_overlay",
            "use_availability_gate",
            "availability_recovery_games",
        )
    ),
    "empirical_minutes_v2": frozenset(_MINUTES_V2_BASELINE),
    "empirical_minutes_v3": frozenset(_MINUTES_V2_BASELINE),
    "other_player": frozenset(_OTHER_BASELINE),
    "other_match_conditioned": frozenset((*_OTHER_BASELINE, "match_shrinkage")),
    "other_priors": frozenset(),
    "dixon_coles": frozenset(_DC_BASELINE),
    "dixon_coles_twoscale": frozenset(
        (*_DC_BASELINE, "xi_team", "xi_global", "long_prior_strength")
    ),
    "poisson_score": frozenset(_DC_BASELINE),
    "odds_1x2": frozenset(
        ("use_closing_proxy", "fallback_p_home", "fallback_p_draw", "fallback_p_away")
    ),
    "odds_poisson": frozenset(
        (
            "use_closing_proxy",
            "use_over_under",
            "fallback_lambda_home",
            "fallback_lambda_away",
        )
    ),
}

# Per-kind param-schema version (absent = 1). Bump a kind's version when the
# meaning or default of an existing param changes, so specs that rely on the
# old behaviour hash differently. Adding a default-off param does not bump it.
# A version above 1 is written into the hash payload as ``params_schema``.
PARAM_SCHEMA_VERSIONS: dict[str, int] = {}


def param_schema_version(kind: str) -> int:
    """Return the param-schema version for ``kind`` (1 when undeclared)."""
    return PARAM_SCHEMA_VERSIONS.get(kind, 1)


def params_for_hash(kind: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Return the params payload ``spec_hash`` v2 writes for a typed kind.

    Baseline fields (``HASH_BASELINE_FIELDS``) are always present with their
    resolved values, exactly as hash v1 wrote them. Any other field is kept
    only when its resolved value differs from the resolved empty-params
    default, so adding a default-off param leaves every hash unchanged.

    Args:
        kind: Registered component kind in ``PARAMS_BY_KIND``.
        raw: ``ModelSpec.params`` mapping.

    Returns:
        Resolved params minus non-baseline fields at their default.

    Raises:
        KeyError: Unknown component kind.
        ValueError: Validation failed.
    """
    resolved = resolve_component_params(kind, raw)
    defaults = resolve_component_params(kind, {})
    baseline = HASH_BASELINE_FIELDS.get(kind, frozenset())
    return {
        key: value
        for key, value in resolved.items()
        if key in baseline or value != defaults.get(key)
    }


def resolve_component_params(kind: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate ``raw`` and return a fully resolved params dict.

    Applies Dixon–Coles' dynamic ``use_closing_proxy`` default so the dump
    matches today's ``.get(..., default_proxy)`` behaviour.

    Args:
        kind: Registered component kind.
        raw: ``ModelSpec.params`` mapping.

    Returns:
        Resolved params including defaults.

    Raises:
        KeyError: Unknown component kind.
        ValueError: Validation failed.
    """
    model = PARAMS_BY_KIND[kind]
    params = parse_component_params(model, raw)
    dump = params.model_dump()
    if kind in _DC_KINDS and dump["use_closing_proxy"] is None:
        dump["use_closing_proxy"] = float(dump["market_1x2_strength"]) > 0
    return dump


def parse_component_params[T: BaseModel](model: type[T], raw: dict[str, Any]) -> T:
    """Validate ``raw`` into ``model``, re-raising as ``ValueError``.

    Component ``__init__`` methods historically raise ``ValueError`` for bad
    params; wrapping keeps that contract while pydantic supplies defaults and
    ``extra="forbid"``.

    Args:
        model: Params class for one component kind.
        raw: ``ModelSpec.params`` mapping.

    Returns:
        Validated params instance.

    Raises:
        ValueError: Validation failed (unknown key, wrong type, or constraint).
    """
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc

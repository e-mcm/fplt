"""Pandera schemas for staged tables. Every table carries ``available_at``."""

from __future__ import annotations

from datetime import datetime

import pandera.polars as pa
import polars as pl

from fplt.schemas.coverage import CoverageUniverse
from fplt.schemas.outcomes import FixtureOutcomesSchema, PlayerFixtureOutcomesSchema
from fplt.schemas.probability import probability_field


class PlayersSchema(pa.DataFrameModel):
    """One row per player per season per capture (``available_at``).

    PIT-versioned: readers outside ``PITView`` must take the latest row per
    ``player_key`` (e.g. ``fplt.analysis.this_week.latest_rows``); joining raw
    fans out every player (#379).
    """

    season: str
    player_key: int
    element_id: int
    team_key: int
    position: str
    web_name: str
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("team")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "player_key", "available_at"]  # noqa: RUF012


class TeamsSchema(pa.DataFrameModel):
    """One row per team per season per capture (``available_at``).

    PIT-versioned like ``PlayersSchema``: take the latest row per ``team_key``
    before joining (#379).
    """

    season: str
    team_key: int
    team_id: int
    name: str
    short_name: str
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("team")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "team_key", "available_at"]  # noqa: RUF012


class GameweeksSchema(pa.DataFrameModel):
    """One row per gameweek per season with deadline and completion flags."""

    season: str
    gw: int = pa.Field(ge=1, le=38)
    deadline_time: datetime
    finished: bool
    data_checked: bool
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("gameweek")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "gw", "available_at"]  # noqa: RUF012


class FixturesSchema(pa.DataFrameModel):
    """One row per fixture per season with kickoff, score, and finish state."""

    season: str
    fixture_id: int
    gw: int = pa.Field(ge=1, le=38)
    team_h_key: int
    team_a_key: int
    kickoff_time: datetime
    team_h_score: int = pa.Field(nullable=True, ge=0)
    team_a_score: int = pa.Field(nullable=True, ge=0)
    finished: bool
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("gameweek")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "fixture_id", "available_at"]  # noqa: RUF012


class PlayerStatusSchema(pa.DataFrameModel):
    """Per-snapshot availability tags from bootstrap-static.

    ``chance_of_playing`` is FPL ``chance_of_playing_next_round``.
    ``chance_of_playing_this_round`` is the sibling this-round field (nullable).
    ``news_added`` is when FPL last stamped the news string (nullable).
    """

    season: str
    player_key: int
    status: str
    news: str
    news_added: datetime = pa.Field(nullable=True)
    price: int = pa.Field(ge=0)
    ep_next: float = pa.Field(nullable=True)
    chance_of_playing: float = pa.Field(nullable=True, ge=0, le=100)
    chance_of_playing_this_round: float = pa.Field(nullable=True, ge=0, le=100)
    penalties_order: int = pa.Field(nullable=True, ge=1)
    corners_and_indirect_freekicks_order: int = pa.Field(nullable=True, ge=1)
    direct_freekicks_order: int = pa.Field(nullable=True, ge=1)
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("player")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "player_key", "available_at"]  # noqa: RUF012


class UnderstatPlayerMatchSchema(pa.DataFrameModel):
    """One player's Understat match row.

    ``player_key`` is null when the Understat id has not been mapped onto an
    FPL element code. ``minutes`` is the Understat ``time`` field. ``shots``,
    ``key_passes``, ``xg_chain``, and ``xg_buildup`` come from the roster when
    present (else 0) so OpenFPL-style samples can be built without a second
    scrape.
    """

    season: str
    match_id: int
    understat_player_id: int
    player_key: int = pa.Field(nullable=True)
    team_key: int
    xg: float = pa.Field(ge=0)
    xa: float = pa.Field(ge=0)
    shots: int = pa.Field(ge=0)
    key_passes: int = pa.Field(ge=0)
    xg_chain: float = pa.Field(ge=0)
    xg_buildup: float = pa.Field(ge=0)
    minutes: int = pa.Field(ge=0)
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("team", timing="result")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "match_id", "understat_player_id", "available_at"]  # noqa: RUF012


class UnderstatTeamMatchSchema(pa.DataFrameModel):
    """One team's Understat match row (Deep / PPDA / xG).

    Sourced from the league-page ``teamsData`` history (not ``getMatchData``).
    ``match_id`` is joined from the season dates list on kickoff + side.
    """

    season: str
    match_id: int
    team_key: int
    deep: float = pa.Field(ge=0)
    deep_allowed: float = pa.Field(ge=0)
    ppda_att: float = pa.Field(ge=0)
    ppda_def: float = pa.Field(ge=0)
    ppda_allowed_att: float = pa.Field(ge=0)
    ppda_allowed_def: float = pa.Field(ge=0)
    xg: float = pa.Field(ge=0)
    xga: float = pa.Field(ge=0)
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("team", timing="result")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "match_id", "team_key", "available_at"]  # noqa: RUF012


class PlayerFixtureStatsSchema(pa.DataFrameModel):
    """One player's FPL match stats for a single fixture (player–fixture grain)."""

    season: str
    gw: int = pa.Field(ge=1, le=38)
    player_key: int
    fixture_id: int
    minutes: int = pa.Field(ge=0)
    total_points: int
    goals_scored: int = pa.Field(ge=0)
    assists: int = pa.Field(ge=0)
    clean_sheets: int = pa.Field(ge=0)
    goals_conceded: int = pa.Field(ge=0)
    saves: int = pa.Field(ge=0)
    bonus: int = pa.Field(ge=0)
    yellow_cards: int = pa.Field(ge=0)
    red_cards: int = pa.Field(ge=0)
    own_goals: int = pa.Field(ge=0)
    penalties_saved: int = pa.Field(ge=0)
    penalties_missed: int = pa.Field(ge=0)
    starts: int = pa.Field(ge=0)
    influence: float = pa.Field(ge=0)
    creativity: float = pa.Field(ge=0)
    threat: float = pa.Field(ge=0)
    bps: int
    clearances_blocks_interceptions: int = pa.Field(ge=0)
    tackles: int = pa.Field(ge=0)
    recoveries: int = pa.Field(ge=0)
    defensive_contribution: int = pa.Field(ge=0)
    expected_goals: float = pa.Field(nullable=True, ge=0)
    expected_assists: float = pa.Field(nullable=True, ge=0)
    expected_goal_involvements: float = pa.Field(nullable=True, ge=0)
    expected_goals_conceded: float = pa.Field(nullable=True, ge=0)
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("fixture", timing="result")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "player_key", "fixture_id", "available_at"]  # noqa: RUF012


class PlayerInjuriesSchema(pa.DataFrameModel):
    """One API-Football injury / suspension row at a capture time.

    ``player_key`` / ``team_key`` are null when the API id is unmapped.
    ``api_fixture_id`` is the upstream fixture id (0 when the payload names
    none). ``fixture_id`` is its FPL fixture, mapped at staging on season +
    ``team_key`` + UTC match date (``STAGING_VERSION`` 11). Null means the
    mapping is missing (no or ambiguous match), not that the tag is
    player-level, so the F4 coverage check counts it as missing.
    ``category`` is ``out`` or ``doubtful`` for the minutes gate overlay.
    """

    season: str
    player_key: int = pa.Field(nullable=True)
    api_player_id: int
    team_key: int = pa.Field(nullable=True)
    api_team_id: int
    api_fixture_id: int
    fixture_id: int = pa.Field(nullable=True)
    injury_type: str
    reason: str
    category: str
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("season")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "api_player_id", "api_fixture_id", "available_at"]  # noqa: RUF012


class PlayerTransfersSchema(pa.DataFrameModel):
    """Crowd transfers and ownership for one player ahead of one gameweek.

    ``transfers_in`` / ``transfers_out`` / ``transfers_balance`` count FPL
    managers' moves made before GW ``gw``'s deadline, and ``selected`` is the
    number of managers owning the player for that GW. In vaastav's
    ``merged_gw.csv`` a GW-``N`` row's ``transfers_balance`` tracks the
    ownership change *into* GW ``N`` (correlation 0.97 on 2026-27 GW2-9, against
    0.33 for the change after it), so ``available_at`` is GW ``N``'s deadline.
    ``source = "fpl_api"`` rows come from each bootstrap snapshot: the counts
    so far into the next GW, ``available_at = captured_at``. Where both sources
    stage one ``(season, gw, player_key)``, only the FPL API rows are kept
    (``SOURCE_PRECEDENCE``).
    """

    season: str
    gw: int = pa.Field(ge=1, le=38)
    player_key: int
    transfers_in: int = pa.Field(ge=0)
    transfers_out: int = pa.Field(ge=0)
    transfers_balance: int
    selected: int = pa.Field(ge=0)
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("player")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "gw", "player_key", "available_at"]  # noqa: RUF012


class MatchOddsSchema(pa.DataFrameModel):
    """Bookmaker 1X2 (+ O/U 2.5) for one EPL match.

    Sourced from football-data.co.uk (``source=football_data``) and, for
    upcoming fixtures only, The Odds API (``source=the_odds_api``,
    ``prematch_captured`` rows, bookmaker means). ``odds_kind`` discriminates:

    - ``closing_proxy``: closing lines with ``available_at = kickoff``. Pre-KO
      proxy, **not** FPL deadline PIT.
    - ``prematch_scheduled``: non-closing columns only, with ``available_at``
      at the conservative football-data collection estimate (Fri/Tue 17:00
      London). Use the deadline coverage gate before board use.
    - ``prematch_captured``: the same non-closing columns from
      ``fixtures.csv``, or a The Odds API capture (upcoming matches), with
      ``available_at`` = capture
      time. One row per capture whose line changed (unchanged recaptures
      collapse at write), so ``PITView.latest`` sees the last line before
      the deadline.

    ``fixture_id`` is null until joined to staged FPL fixtures on
    ``(season, team_h_key, team_a_key, kickoff date)``.
    """

    season: str
    fixture_id: int = pa.Field(nullable=True)
    team_h_key: int
    team_a_key: int
    kickoff_time: datetime
    home_odds: float = pa.Field(gt=1.0)
    draw_odds: float = pa.Field(gt=1.0)
    away_odds: float = pa.Field(gt=1.0)
    over_25_odds: float = pa.Field(nullable=True, gt=1.0)
    under_25_odds: float = pa.Field(nullable=True, gt=1.0)
    odds_kind: str
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse(
        "fixture",
        fallback_key=("team_h_key", "team_a_key", "kickoff_time"),
        first_target_only=True,
    )

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = [  # noqa: RUF012
            "season",
            "team_h_key",
            "team_a_key",
            "kickoff_time",
            "odds_kind",
            "available_at",
        ]


class PredictedLineupsSchema(pa.DataFrameModel):
    """Near-deadline predicted XI / bench / out rows with PIT stamps.

    Grain: one row per ``(season, team_key, fixture_id, player_key,
    available_at)``. ``role`` is ``start``, ``bench``, or ``out``.
    ``confidence`` is in ``[0, 1]`` when the source publishes a likelihood.
    ``fixture_id`` may be null until joined to the team's next unfinished
    FPL fixture(s). Sources: experimental ``touchline_wire`` (flagged) or
    ``api_football`` lineups when a key is configured — never FFS/X scrapes.
    """

    season: str
    team_key: int
    fixture_id: int = pa.Field(nullable=True)
    player_key: int = pa.Field(nullable=True)
    element_id: int = pa.Field(nullable=True)
    role: str
    confidence: float = probability_field(nullable=True)
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("team")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "team_key", "fixture_id", "player_key", "available_at"]  # noqa: RUF012


class CompetitionFixturesSchema(pa.DataFrameModel):
    """Cup / Europe fixtures from API-Football for all-comp rest features.

    Grain: one row per ``(season, api_fixture_id, available_at)``. Only
    fixtures involving at least one mapped EPL ``team_key`` are staged.
    ``competition`` is a stable label from
    ``configs/api_football/competitions.yaml`` (e.g. ``ucl``, ``fa_cup``).
    ``available_at`` is the raw capture stamp (PIT).
    """

    season: str
    api_fixture_id: int
    competition: str
    league_id: int
    team_h_key: int = pa.Field(nullable=True)
    team_a_key: int = pa.Field(nullable=True)
    api_team_h_id: int
    api_team_a_id: int
    kickoff_time: datetime
    available_at: datetime
    source: str

    _coverage_universe = CoverageUniverse("season")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "api_fixture_id", "available_at"]  # noqa: RUF012


STAGED_SCHEMAS: dict[str, type[pa.DataFrameModel]] = {
    "players": PlayersSchema,
    "teams": TeamsSchema,
    "gameweeks": GameweeksSchema,
    "fixtures": FixturesSchema,
    "player_status": PlayerStatusSchema,
    "player_fixture_stats": PlayerFixtureStatsSchema,
    "understat_player_matches": UnderstatPlayerMatchSchema,
    "understat_team_matches": UnderstatTeamMatchSchema,
    "player_injuries": PlayerInjuriesSchema,
    "player_transfers": PlayerTransfersSchema,
    "match_odds": MatchOddsSchema,
    "predicted_lineups": PredictedLineupsSchema,
    "competition_fixtures": CompetitionFixturesSchema,
    "player_fixture_outcomes": PlayerFixtureOutcomesSchema,
    "fixture_outcomes": FixtureOutcomesSchema,
}


def grain(schema: type[pa.DataFrameModel]) -> list[str]:
    """Return a schema's declared grain (``Config.unique``) as a list.

    Args:
        schema: A pandera model that declares ``Config.unique``.

    Returns:
        The grain columns in declaration order.

    Raises:
        ValueError: ``schema`` declares no grain.
    """
    unique = schema.to_schema().unique
    if not unique:
        raise ValueError(f"{schema.__name__} declares no Config.unique")
    return [unique] if isinstance(unique, str) else list(unique)


# Grain of each staged table, read from its schema (design §4 "Declared grain").
# Versioned tables end in ``available_at``; outcomes replace on their natural
# key (corrections → new curated build), so theirs has no ``available_at``.
TABLE_KEYS: dict[str, list[str]] = {
    name: grain(schema) for name, schema in STAGED_SCHEMAS.items()
}


def entity_key(name: str) -> list[str]:
    """Return the entity key of a staged table: its grain without ``available_at``.

    One entity (a player, a fixture, a player-fixture) has one row per
    ``available_at`` version; the entity key names it across versions
    (design §4.4). It is derived, never declared, so it cannot drift from
    ``Config.unique``.

    Args:
        name: Staged table name.

    Returns:
        ``TABLE_KEYS[name]`` without ``available_at``, in grain order.

    Raises:
        KeyError: ``name`` is not a staged table.
    """
    try:
        keys = TABLE_KEYS[name]
    except KeyError:
        raise KeyError(f"unknown staged table {name!r}") from None
    return [key for key in keys if key != "available_at"]


def coverage_universe(name: str) -> CoverageUniverse:
    """Return the coverage universe a staged table declares (F4, design §5.2).

    Read from the schema's own ``_coverage_universe`` class attribute, next to
    its ``Config.unique`` grain, so it cannot be inherited by accident.

    Args:
        name: Staged table name.

    Returns:
        The table's ``CoverageUniverse``.

    Raises:
        KeyError: ``name`` is not a staged table, or its schema declares no
            universe.
    """
    try:
        schema = STAGED_SCHEMAS[name]
    except KeyError:
        raise KeyError(f"unknown staged table {name!r}") from None
    universe = vars(schema).get("_coverage_universe")
    if not isinstance(universe, CoverageUniverse):
        raise KeyError(f"{schema.__name__} declares no _coverage_universe")
    return universe


# Tables whose restaged snapshot copies collapse when written (D2 / #609).
# Live FPL captures restage every played fixture at each capture, so without
# this a player-fixture held hundreds of identical rows. A row is kept only
# when its values differ from the previous copy of the same entity (its
# ``entity_key``, ordered by ``available_at``): an unchanged recapture adds
# nothing, the earliest ``available_at`` of each unchanged run survives, and a
# later FPL correction stays a new row with its own later ``available_at``.
COLLAPSE_UNCHANGED_KEYS: dict[str, list[str]] = {
    name: entity_key(name)
    for name in (
        "player_fixture_stats",
        # fixtures.csv is captured several times a day; unchanged lines collapse.
        "match_odds",
        # Every bootstrap capture restages the next GW's crowd counts.
        "player_transfers",
    )
}

# Tables that two sources stage for one entity (design §4.4 / §4.6), with the
# sources in preference order. At write, each entity (``entity_key``) keeps
# only the rows of its most preferred source present. vaastav publishes a GW's
# crowd counts after it is played, stamped at that GW's deadline, so a
# backtest would read a row live never has at that deadline; the FPL API rows
# are what a live run sees.
SOURCE_PRECEDENCE: dict[str, tuple[str, ...]] = {
    "player_transfers": ("fpl_api", "vaastav"),
    "players": ("fpl_api", "vaastav"),
}

# ``SOURCE_PRECEDENCE`` tables whose entity lives through a season and so has
# many versions (``players``: one row per capture or club spell). There the
# preferred source wins from the entity's first preferred row onward, and a
# less preferred row before it is kept: live FPL API captures of 2026-27 start
# on 2026-11-19, and the vaastav club spells before that date are the only
# record of who a player was at for GW1-10 (outcome clubs, design §7.2).
SOURCE_PRECEDENCE_KEEPS_EARLIER: frozenset[str] = frozenset({"players"})

# Nullable columns whose null is a value, not missing data (F4 coverage,
# design §5.2). The coverage check leaves them out; a source whose declared
# columns are all listed here is measured by row presence instead. Every other
# nullable staged column counts null as missing.
NULL_IS_VALUE: dict[str, frozenset[str]] = {
    # Null until the match is played.
    "fixtures": frozenset({"team_h_score", "team_a_score"}),
    "player_status": frozenset(
        {
            # FPL leaves both chances null for a fully available player.
            "chance_of_playing",
            "chance_of_playing_this_round",
            # Null when the player has no news.
            "news_added",
            # Null when the player is not on that set-piece order.
            "penalties_order",
            "corners_and_indirect_freekicks_order",
            "direct_freekicks_order",
        }
    ),
    # Null when the cup / Europe opponent is not a Premier League club.
    "competition_fixtures": frozenset({"team_h_key", "team_a_key"}),
}

POLARS_SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    "players": {
        "season": pl.Utf8(),
        "player_key": pl.Int64(),
        "element_id": pl.Int64(),
        "team_key": pl.Int64(),
        "position": pl.Utf8(),
        "web_name": pl.Utf8(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "teams": {
        "season": pl.Utf8(),
        "team_key": pl.Int64(),
        "team_id": pl.Int64(),
        "name": pl.Utf8(),
        "short_name": pl.Utf8(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "gameweeks": {
        "season": pl.Utf8(),
        "gw": pl.Int64(),
        "deadline_time": pl.Datetime(time_zone="UTC"),
        "finished": pl.Boolean(),
        "data_checked": pl.Boolean(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "fixtures": {
        "season": pl.Utf8(),
        "fixture_id": pl.Int64(),
        "gw": pl.Int64(),
        "team_h_key": pl.Int64(),
        "team_a_key": pl.Int64(),
        "kickoff_time": pl.Datetime(time_zone="UTC"),
        "team_h_score": pl.Int64(),
        "team_a_score": pl.Int64(),
        "finished": pl.Boolean(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "player_status": {
        "season": pl.Utf8(),
        "player_key": pl.Int64(),
        "status": pl.Utf8(),
        "news": pl.Utf8(),
        "news_added": pl.Datetime(time_zone="UTC"),
        "price": pl.Int64(),
        "ep_next": pl.Float64(),
        "chance_of_playing": pl.Float64(),
        "chance_of_playing_this_round": pl.Float64(),
        "penalties_order": pl.Int64(),
        "corners_and_indirect_freekicks_order": pl.Int64(),
        "direct_freekicks_order": pl.Int64(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "player_fixture_stats": {
        "season": pl.Utf8(),
        "gw": pl.Int64(),
        "player_key": pl.Int64(),
        "fixture_id": pl.Int64(),
        "minutes": pl.Int64(),
        "total_points": pl.Int64(),
        "goals_scored": pl.Int64(),
        "assists": pl.Int64(),
        "clean_sheets": pl.Int64(),
        "goals_conceded": pl.Int64(),
        "saves": pl.Int64(),
        "bonus": pl.Int64(),
        "yellow_cards": pl.Int64(),
        "red_cards": pl.Int64(),
        "own_goals": pl.Int64(),
        "penalties_saved": pl.Int64(),
        "penalties_missed": pl.Int64(),
        "starts": pl.Int64(),
        "influence": pl.Float64(),
        "creativity": pl.Float64(),
        "threat": pl.Float64(),
        "bps": pl.Int64(),
        "clearances_blocks_interceptions": pl.Int64(),
        "tackles": pl.Int64(),
        "recoveries": pl.Int64(),
        "defensive_contribution": pl.Int64(),
        "expected_goals": pl.Float64(),
        "expected_assists": pl.Float64(),
        "expected_goal_involvements": pl.Float64(),
        "expected_goals_conceded": pl.Float64(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "understat_player_matches": {
        "season": pl.Utf8(),
        "match_id": pl.Int64(),
        "understat_player_id": pl.Int64(),
        "player_key": pl.Int64(),
        "team_key": pl.Int64(),
        "xg": pl.Float64(),
        "xa": pl.Float64(),
        "shots": pl.Int64(),
        "key_passes": pl.Int64(),
        "xg_chain": pl.Float64(),
        "xg_buildup": pl.Float64(),
        "minutes": pl.Int64(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "understat_team_matches": {
        "season": pl.Utf8(),
        "match_id": pl.Int64(),
        "team_key": pl.Int64(),
        "deep": pl.Float64(),
        "deep_allowed": pl.Float64(),
        "ppda_att": pl.Float64(),
        "ppda_def": pl.Float64(),
        "ppda_allowed_att": pl.Float64(),
        "ppda_allowed_def": pl.Float64(),
        "xg": pl.Float64(),
        "xga": pl.Float64(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "player_injuries": {
        "season": pl.Utf8(),
        "player_key": pl.Int64(),
        "api_player_id": pl.Int64(),
        "team_key": pl.Int64(),
        "api_team_id": pl.Int64(),
        "api_fixture_id": pl.Int64(),
        "fixture_id": pl.Int64(),
        "injury_type": pl.Utf8(),
        "reason": pl.Utf8(),
        "category": pl.Utf8(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "player_transfers": {
        "season": pl.Utf8(),
        "gw": pl.Int64(),
        "player_key": pl.Int64(),
        "transfers_in": pl.Int64(),
        "transfers_out": pl.Int64(),
        "transfers_balance": pl.Int64(),
        "selected": pl.Int64(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "match_odds": {
        "season": pl.Utf8(),
        "fixture_id": pl.Int64(),
        "team_h_key": pl.Int64(),
        "team_a_key": pl.Int64(),
        "kickoff_time": pl.Datetime(time_zone="UTC"),
        "home_odds": pl.Float64(),
        "draw_odds": pl.Float64(),
        "away_odds": pl.Float64(),
        "over_25_odds": pl.Float64(),
        "under_25_odds": pl.Float64(),
        "odds_kind": pl.Utf8(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "predicted_lineups": {
        "season": pl.Utf8(),
        "team_key": pl.Int64(),
        "fixture_id": pl.Int64(),
        "player_key": pl.Int64(),
        "element_id": pl.Int64(),
        "role": pl.Utf8(),
        "confidence": pl.Float64(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "competition_fixtures": {
        "season": pl.Utf8(),
        "api_fixture_id": pl.Int64(),
        "competition": pl.Utf8(),
        "league_id": pl.Int64(),
        "team_h_key": pl.Int64(),
        "team_a_key": pl.Int64(),
        "api_team_h_id": pl.Int64(),
        "api_team_a_id": pl.Int64(),
        "kickoff_time": pl.Datetime(time_zone="UTC"),
        "available_at": pl.Datetime(time_zone="UTC"),
        "source": pl.Utf8(),
    },
    "player_fixture_outcomes": {
        "season": pl.Utf8(),
        "gw": pl.Int64(),
        "fixture_id": pl.Int64(),
        "player_key": pl.Int64(),
        "team_key": pl.Int64(),
        "pts": pl.Int64(),
        "minutes": pl.Int64(),
        "goals": pl.Int64(),
        "assists": pl.Int64(),
        "clean_sheets": pl.Int64(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "schema_version": pl.Int64(),
        "source": pl.Utf8(),
    },
    "fixture_outcomes": {
        "season": pl.Utf8(),
        "gw": pl.Int64(),
        "fixture_id": pl.Int64(),
        "team_h_key": pl.Int64(),
        "team_a_key": pl.Int64(),
        "team_h_score": pl.Int64(),
        "team_a_score": pl.Int64(),
        "available_at": pl.Datetime(time_zone="UTC"),
        "schema_version": pl.Int64(),
        "source": pl.Utf8(),
    },
}

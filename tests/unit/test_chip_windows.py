"""Chip-use windows and rule-based landmark assignment."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from fplt.optimise.chip_windows import (
    ChipUseWindows,
    chip_arm_model_id,
    chip_use_windows_payload,
    format_chip_use_windows,
    gameweek_landmarks,
    is_counterfactual_rules,
    parse_chip_arm_model_id,
    rule_based_chip_windows,
    rules_label,
    team_fixture_counts,
    window_uses_left,
)
from fplt.optimise.decisions import read_chip_windows, write_chip_windows
from fplt.optimise.state import ChipInventory, ChipPlay
from fplt.scoring.chips import ChipRules
from tests.builders import (
    staged_fixtures,
    with_duplicated_rows,
    with_shuffled_rows,
)


def test_forced_must_subset_allowed_and_not_collide() -> None:
    with pytest.raises(ValidationError, match="subset"):
        ChipUseWindows(
            allowed={"bboost": frozenset({10})},
            forced={"bboost": frozenset({10, 11})},
        )
    with pytest.raises(ValidationError, match="no_chip"):
        ChipUseWindows(
            forced={"bboost": frozenset({10})},
            no_chip=frozenset({10}),
        )
    with pytest.raises(ValidationError, match="one forced"):
        ChipUseWindows(
            forced={"bboost": frozenset({10}), "3xc": frozenset({10})},
        )


def test_allows_and_requires() -> None:
    windows = ChipUseWindows(
        allowed={"bboost": frozenset({8, 9})},
        forced={"bboost": frozenset({8})},
        no_chip=frozenset({12}),
    )
    assert windows.allows("bboost", 8)
    assert windows.requires("bboost", 8)
    assert not windows.allows("bboost", 10)
    assert not windows.allows("bboost", 12)
    assert windows.allows("3xc", 9)


def test_format_and_payload_chip_use_windows() -> None:
    windows = ChipUseWindows(
        allowed={"bboost": frozenset({8, 9}), "3xc": frozenset({10})},
        forced={"bboost": frozenset({8})},
        no_chip=frozenset({12}),
    )
    text = format_chip_use_windows(windows)
    assert "allowed=" in text
    assert "bboost:[8,9]" in text
    assert "forced=" in text
    assert "no_chip=12" in text
    payload = chip_use_windows_payload(windows)
    assert payload["allowed"]["bboost"] == [8, 9]
    assert payload["forced"]["bboost"] == [8]
    assert payload["no_chip"] == [12]


def test_must_use_validation() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        ChipUseWindows(must_use={"freehit": frozenset()})
    with pytest.raises(ValidationError, match="both forced and must_use"):
        ChipUseWindows(
            forced={"freehit": frozenset({19})},
            must_use={"freehit": frozenset({17, 18, 19})},
        )
    with pytest.raises(ValidationError, match="must_use weeks .* subset"):
        ChipUseWindows(
            allowed={"freehit": frozenset({17})},
            must_use={"freehit": frozenset({17, 18})},
        )
    with pytest.raises(ValidationError, match="must_use weeks .* no_chip"):
        ChipUseWindows(
            must_use={"freehit": frozenset({17, 18})}, no_chip=frozenset({18})
        )
    with pytest.raises(ValidationError, match="1..38"):
        ChipUseWindows(must_use={"freehit": frozenset({39})})


def test_format_and_payload_show_must_use_only_when_set() -> None:
    plain = ChipUseWindows(forced={"bboost": frozenset({8})})
    assert "must_use" not in format_chip_use_windows(plain)
    assert "must_use" not in chip_use_windows_payload(plain)
    windows = ChipUseWindows(must_use={"freehit": frozenset({19, 17, 18})})
    assert format_chip_use_windows(windows).endswith(" must_use=freehit:[17,18,19]")
    assert chip_use_windows_payload(windows)["must_use"] == {"freehit": [17, 18, 19]}


def test_chip_windows_ledger_round_trip(tmp_path: Path) -> None:
    windows = ChipUseWindows(
        allowed={"bboost": frozenset({5, 19})},
        forced={"bboost": frozenset({19})},
        no_chip=frozenset({6}),
    )
    path = write_chip_windows(
        tmp_path,
        model_id="m::chip_optimised",
        season="2025-26",
        windows_by_gw={5: windows},
    )
    assert path.exists()
    frame = read_chip_windows(tmp_path)
    assert frame.height == 1
    row = frame.row(0, named=True)
    assert row["model_id"] == "m::chip_optimised"
    assert row["gw"] == 5
    assert "5" in str(row["allowed"])
    assert "19" in str(row["forced"])
    assert "6" in str(row["no_chip"])
    # Replacing the same key keeps a single row.
    updated = ChipUseWindows(allowed={"3xc": frozenset({5})})
    write_chip_windows(
        tmp_path,
        model_id="m::chip_optimised",
        season="2025-26",
        windows_by_gw={5: updated},
    )
    again = read_chip_windows(tmp_path)
    assert again.height == 1
    assert "3xc" in str(again.row(0, named=True)["allowed"])


def test_team_fixture_counts_and_landmarks() -> None:
    fixtures = staged_fixtures(
        pl.DataFrame(
            {
                "season": ["2024-25"] * 5,
                "gw": [10, 10, 10, 11, 11],
                "team_h_key": [1, 1, 3, 1, 2],
                "team_a_key": [2, 3, 4, 2, 3],
            }
        )
    )
    counts = team_fixture_counts(fixtures, season="2024-25")
    assert (
        counts.filter((pl.col("gw") == 10) & (pl.col("team_key") == 1))["n_fixtures"][0]
        == 2
    )
    landmarks = gameweek_landmarks(counts)
    gw10 = landmarks.filter(pl.col("gw") == 10).row(0, named=True)
    assert gw10["n_double_teams"] >= 1
    gw11 = landmarks.filter(pl.col("gw") == 11).row(0, named=True)
    assert gw11["n_blank_teams"] >= 1


def test_team_fixture_counts_count_each_fixture_once() -> None:
    """Staged fixtures keep every capture; count each fixture's latest row (grain).

    Fixture 1 was captured twice in GW10. Fixture 2 was first scheduled in
    GW10 and then moved to GW12. Raw rows made teams 1 and 2 look like a
    GW10 double and left teams 3 and 4 a fixture in GW10 too.
    """
    early = datetime(2024, 8, 1, tzinfo=UTC)
    late = datetime(2024, 9, 1, tzinfo=UTC)
    fixtures = pl.DataFrame(
        {
            "season": ["2024-25"] * 4,
            "fixture_id": [1, 2, 1, 2],
            "gw": [10, 12, 10, 10],
            "team_h_key": [1, 3, 1, 3],
            "team_a_key": [2, 4, 2, 4],
            "available_at": [late, late, early, early],
        }
    )
    counts = team_fixture_counts(fixtures, season="2024-25")
    assert counts.rows() == [(10, 1, 1), (10, 2, 1), (12, 3, 1), (12, 4, 1)]
    landmarks = gameweek_landmarks(counts)
    assert landmarks["n_double_teams"].to_list() == [0, 0]
    assert landmarks["n_blank_teams"].to_list() == [2, 2]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_team_fixture_counts_ignore_restaged_copies_and_row_order(seed: int) -> None:
    """Kind guard (grain): re-captured and shuffled rows leave counts unchanged."""
    fixtures = _landmark_fixtures()
    expected = team_fixture_counts(fixtures, season="2024-25")
    noisy = with_shuffled_rows(with_duplicated_rows(fixtures), seed)
    assert team_fixture_counts(noisy, season="2024-25").equals(expected)


def test_rule_based_assigns_one_chip_per_landmark() -> None:
    fixtures = _landmark_fixtures()
    rules = ChipRules.for_season("2025-26")
    predictions = pl.DataFrame(
        {
            "gw": [10, 10, 28, 28],
            "player_key": [1, 2, 1, 2],
            "xpts": [20.0, 5.0, 12.0, 18.0],
        }
    )
    windows = rule_based_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        predictions=predictions,
        gameweeks=list(range(1, 39)),
    )
    assert windows.forced["bboost"]
    assert windows.forced["3xc"]
    assert windows.forced["freehit"]
    assert windows.forced["wildcard"]
    used = [gw for weeks in windows.forced.values() for gw in weeks]
    assert len(used) == len(set(used))
    for chip, weeks in windows.forced.items():
        assert weeks <= windows.allowed[chip]


def test_rule_based_skips_chips_already_spent_in_their_window() -> None:
    """Regression (workflow): a rebuilt rule-based plan re-forced spent chips.

    Rebuilt each deadline, the baseline must not force Bench Boost again in a
    half where it was already played; the other half's grant is untouched.
    """
    fixtures = _landmark_fixtures()
    rules = ChipRules.for_season("2025-26")
    full = rule_based_chip_windows(
        fixtures, season="2024-25", rules=rules, gameweeks=list(range(1, 39))
    )
    assert any(gw <= 19 for gw in full.forced["bboost"])
    spent = ChipInventory(
        remaining={"wildcard": 2, "freehit": 2, "bboost": 1, "3xc": 2},
        played=[ChipPlay(name="bboost", gw=3)],
    )
    windows = rule_based_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        gameweeks=list(range(1, 39)),
        inventory=spent,
    )
    bboost = windows.forced["bboost"]
    assert not any(gw <= 19 for gw in bboost)
    assert {gw for gw in full.forced["bboost"] if gw >= 20} == set(bboost)
    # Triple Captain now takes the biggest first-half double BB left free.
    assert 10 in windows.forced["3xc"]


def test_rule_based_forces_nothing_for_a_chip_with_no_uses_left() -> None:
    rules = ChipRules.for_season("2025-26")
    none_left = ChipInventory(
        remaining={"wildcard": 2, "freehit": 2, "bboost": 0, "3xc": 2},
        played=[],
    )
    windows = rule_based_chip_windows(
        _landmark_fixtures(),
        season="2024-25",
        rules=rules,
        gameweeks=list(range(1, 39)),
        inventory=none_left,
    )
    assert "bboost" not in windows.forced
    assert "bboost" not in windows.allowed


def test_window_uses_left_counts_plays_inside_the_window_only() -> None:
    rules = ChipRules.for_season("2025-26")
    first, second = rules.windows
    inventory = ChipInventory(
        remaining={"wildcard": 1, "freehit": 2, "bboost": 2, "3xc": 2},
        played=[ChipPlay(name="wildcard", gw=5)],
    )
    assert window_uses_left(rules, inventory, "wildcard", first) == 0
    assert window_uses_left(rules, inventory, "wildcard", second) == 1
    assert window_uses_left(rules, None, "wildcard", first) == 1
    empty = ChipInventory(
        remaining={"wildcard": 0, "freehit": 2, "bboost": 2, "3xc": 2},
        played=[],
    )
    assert window_uses_left(rules, empty, "wildcard", second) == 0


def test_rules_label_marks_counterfactual() -> None:
    assert rules_label("2025-26", "2025-26") == "2025-26"
    assert rules_label("2024-25", "2025-26") == "2024-25-under-2025/26-rules"
    assert is_counterfactual_rules("2024-25", "2025-26")
    assert not is_counterfactual_rules("2025-26", "2025-26")


def test_chip_arm_model_id_round_trip() -> None:
    encoded = chip_arm_model_id("abc123", "rule_based")
    base, arm = parse_chip_arm_model_id(encoded)
    assert base == "abc123"
    assert arm == "rule_based"
    assert parse_chip_arm_model_id("plain") == ("plain", None)


def _landmark_fixtures() -> pl.DataFrame:
    """Two doubles + one blank per half so BB/TC/FH/WC can all assign."""
    rows: list[dict[str, object]] = []
    # First half: GW10 biggest double, GW12 smaller double, GW11 blank-heavy.
    rows.extend(
        [
            {"season": "2024-25", "gw": 10, "team_h_key": 1, "team_a_key": 2},
            {"season": "2024-25", "gw": 10, "team_h_key": 1, "team_a_key": 3},
            {"season": "2024-25", "gw": 10, "team_h_key": 4, "team_a_key": 5},
            {"season": "2024-25", "gw": 10, "team_h_key": 2, "team_a_key": 4},
            {"season": "2024-25", "gw": 11, "team_h_key": 2, "team_a_key": 3},
            {"season": "2024-25", "gw": 12, "team_h_key": 1, "team_a_key": 2},
            {"season": "2024-25", "gw": 12, "team_h_key": 1, "team_a_key": 3},
        ]
    )
    # Second half mirrors.
    rows.extend(
        [
            {"season": "2024-25", "gw": 28, "team_h_key": 1, "team_a_key": 2},
            {"season": "2024-25", "gw": 28, "team_h_key": 1, "team_a_key": 3},
            {"season": "2024-25", "gw": 28, "team_h_key": 4, "team_a_key": 5},
            {"season": "2024-25", "gw": 28, "team_h_key": 2, "team_a_key": 4},
            {"season": "2024-25", "gw": 29, "team_h_key": 2, "team_a_key": 3},
            {"season": "2024-25", "gw": 30, "team_h_key": 1, "team_a_key": 2},
            {"season": "2024-25", "gw": 30, "team_h_key": 1, "team_a_key": 3},
        ]
    )
    return staged_fixtures(rows)

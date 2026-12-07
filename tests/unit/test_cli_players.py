"""CLI coverage for ``fplt players`` (#783)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from fplt.analysis.players_export import PlayersExport
from fplt.cli import main
from fplt.cli_players import run_players_cli

_TS = datetime(2026, 11, 27, 11, 30, tzinfo=UTC)


def test_main_dispatches_players(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    export = PlayersExport(
        frame=pl.DataFrame(
            {
                "web_name": ["Saka"],
                "total_xpts": [7.0],
                "in_squad": [True],
                "note": [None],
            }
        ),
        selection=None,
        run_id="r_pred",
        season="2026-27",
        gw=13,
        horizon=1,
        mode="single_gw",
    )

    def fake_run(_data_dir: Path, **_kwargs: object) -> PlayersExport:
        return export

    monkeypatch.setattr("fplt.analysis.players_export.run_players", fake_run)
    main(["players", "--data-dir", str(tmp_path), "--format", "md"])
    out = capsys.readouterr().out
    assert "Saka" in out
    assert "true" in out


def test_run_players_cli_uses_settings_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "fplt.cli_players.get_settings",
        lambda: SimpleNamespace(data_dir=tmp_path),
    )

    def boom(*_a: object, **_k: object) -> PlayersExport:
        raise FileNotFoundError("no official pointers")

    monkeypatch.setattr("fplt.analysis.players_export.run_players", boom)
    with pytest.raises(SystemExit) as exc:
        run_players_cli(
            SimpleNamespace(
                data_dir=None,
                players_run=None,
                players_gw=None,
                players_horizon=1,
                players_position=None,
                players_top=None,
                players_my_squad=False,
                players_player=None,
                players_format="md",
            )
        )
    assert exc.value.code == 2

    export = PlayersExport(
        frame=pl.DataFrame({"web_name": ["A"], "x": [1]}),
        selection=None,
        run_id="r",
        season="2026-27",
        gw=1,
        horizon=1,
        mode="table",
    )
    monkeypatch.setattr(
        "fplt.analysis.players_export.run_players",
        lambda *_a, **_k: export,
    )
    # Force format path that does not end with newline (json.dumps without trailing \n).
    monkeypatch.setattr(
        "fplt.analysis.players_export.format_players_frame",
        lambda _frame, _fmt: "row",
    )
    run_players_cli(
        SimpleNamespace(
            data_dir=tmp_path,
            players_run="r",
            players_gw=1,
            players_horizon=None,  # falls back to 1 via `or 1`
            players_position=None,
            players_top=None,
            players_my_squad=False,
            players_player=None,
            players_format=None,  # falls back to md
        )
    )
    assert capsys.readouterr().out.endswith("\n")

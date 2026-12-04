"""B7 model-health runner: resolution, writing, alert-once state, CLI."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.request import Request

import polars as pl
import pytest

from fplt.automation.model_health import ModelHealthConfig
from fplt.automation.model_health_report import (
    ALERTS_SENT_FILE,
    default_season,
    episode_key,
    load_sent_episodes,
    model_health_dir,
    resolve_board_models,
    run_model_health,
)
from fplt.schemas.ledger import LEDGER_COLUMNS, LedgerSchema
from fplt.settings import Settings, get_settings

_SEASON = "2025-26"
_IDS = {"prod_spec": "prod", "chal_spec": "chal"}


def _row(model_id: str, gw: int, player: int, xpts: float, pts: int | None) -> dict:
    return {
        "model_id": model_id,
        "run_kind": "live",
        "as_of_season": _SEASON,
        "as_of_gw": gw,
        "target_season": _SEASON,
        "target_gw": gw,
        "horizon": 1,
        "player_key": player,
        "position": "DEF",
        "fixture_id": 100 + gw,
        "xpts": xpts,
        "xpts_sd": None,
        "p_played": 0.9,
        "p_60": 0.8,
        "p_goal": 0.1,
        "p_assist": 0.1,
        "p_cs": 0.3,
        "p_haul": 0.05,
        "actual_pts": pts,
        "actual_minutes": 90,
        "actual_goals": 0,
        "actual_assists": 0,
        "actual_cs": 0,
    }


def _ledger(n_gws: int) -> pl.DataFrame:
    rows = []
    for gw in range(1, n_gws + 1):
        for player in range(1, 5):
            jitter = 0.1 * ((gw + player) % 3)
            rows.append(_row("prod", gw, player, 4.0 + jitter, 2))
            rows.append(_row("chal", gw, player, 3.0, 2))
    rows.append(_row("prod", 1, 9, 1.0, None) | {"target_season": "2026-27"})
    return LedgerSchema.validate(pl.DataFrame(rows, schema=LEDGER_COLUMNS))


def _cfg(**overrides: object) -> ModelHealthConfig:
    base: dict[str, object] = {
        "challengers": ["chal_spec", "archive:ep_next"],
        "run_kinds": ["live"],
        "n_deciles": 2,
        "alert": {"k": 3.0, "m": 2},
    }
    base.update(overrides)
    return ModelHealthConfig.model_validate(base)


class _Post:
    def __init__(self) -> None:
        self.requests: list[Request] = []

    def __call__(self, request: Request) -> object:
        self.requests.append(request)
        return object()


def _settings() -> Settings:
    return Settings(ntfy_url="https://ntfy.invalid/topic", smtp_host=None)  # type: ignore[arg-type]


def test_resolve_board_models_and_labels() -> None:
    prod, chals, labels = resolve_board_models(
        _cfg(), model_ids=_IDS, primary_spec="prod_spec"
    )
    assert (prod, chals) == ("prod", ("chal", "archive:ep_next"))
    assert labels == {
        "prod": "prod_spec",
        "chal": "chal_spec",
        "archive:ep_next": "archive:ep_next",
    }
    override, _, _ = resolve_board_models(
        _cfg(production="chal_spec"), model_ids=_IDS, primary_spec="prod_spec"
    )
    assert override == "chal"
    with pytest.raises(KeyError):
        resolve_board_models(_cfg(), model_ids={}, primary_spec="prod_spec")


def test_default_season_uses_scored_rows_only() -> None:
    ledger = _ledger(2)
    assert default_season(ledger, "prod") == _SEASON
    assert default_season(ledger, "nobody") is None


def test_run_writes_reports_and_alerts_once(tmp_path: Path) -> None:
    post = _Post()
    kwargs = {
        "config": _cfg(),
        "ledger": _ledger(5),
        "model_ids": _IDS,
        "primary_spec": "prod_spec",
        "notify": True,
        "settings": _settings(),
        "post": post,
    }
    result = run_model_health(tmp_path, **kwargs)  # type: ignore[arg-type]
    assert result is not None
    out = model_health_dir(tmp_path) / f"season={_SEASON}"
    assert sorted(p.name for p in out.iterdir()) == [
        "calibration.parquet",
        "gaps.parquet",
        "summary.md",
        "summary.parquet",
    ]
    assert pl.read_parquet(out / "summary.parquet")["alert"].to_list() == [True]
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "chal_spec (`chal`)" in md
    assert "archive:ep_next" in md
    assert result.notified == (f"{_SEASON}|prod|chal|2",)
    assert len(post.requests) == 1
    state = model_health_dir(tmp_path) / ALERTS_SENT_FILE
    assert json.loads(state.read_text(encoding="utf-8")) == list(result.notified)
    # Same episode again: written, but not re-alerted.
    again = run_model_health(tmp_path, **kwargs)  # type: ignore[arg-type]
    assert again is not None
    assert again.notified == ()
    assert len(post.requests) == 1


def test_no_channel_records_nothing(tmp_path: Path) -> None:
    result = run_model_health(
        tmp_path,
        config=_cfg(),
        ledger=_ledger(5),
        model_ids=_IDS,
        primary_spec="prod_spec",
        notify=True,
        settings=Settings(ntfy_url=None, smtp_host=None),  # type: ignore[arg-type]
        output_dir=tmp_path / "out",
    )
    assert result is not None
    assert result.notified == ()
    assert not (tmp_path / "out" / ALERTS_SENT_FILE).exists()
    assert (tmp_path / "out" / f"season={_SEASON}" / "summary.md").is_file()


def test_no_alert_no_notify_and_window(tmp_path: Path) -> None:
    post = _Post()
    result = run_model_health(
        tmp_path,
        season=_SEASON,
        to_gw=1,
        config=_cfg(),
        ledger=_ledger(5),
        model_ids=_IDS,
        primary_spec="prod_spec",
        notify=True,
        settings=_settings(),
        post=post,
    )
    assert result is not None
    assert result.board.alerts.is_empty()
    assert result.notified == ()
    assert post.requests == []


def test_no_scored_season_returns_none(tmp_path: Path) -> None:
    assert (
        run_model_health(
            tmp_path,
            config=_cfg(),
            ledger=_ledger(0),
            model_ids=_IDS,
            primary_spec="prod_spec",
        )
        is None
    )


def test_defaults_resolve_committed_specs_and_empty_store(tmp_path: Path) -> None:
    """With no injected inputs the committed config/specs load; no runs → None."""
    assert run_model_health(tmp_path) is None


def test_load_sent_episodes_tolerates_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    assert load_sent_episodes(path) == set()
    path.write_text("{not json", encoding="utf-8")
    assert load_sent_episodes(path) == set()
    path.write_text('{"a": 1}', encoding="utf-8")
    assert load_sent_episodes(path) == set()
    path.write_text('["x", 3]', encoding="utf-8")
    assert load_sent_episodes(path) == {"x", "3"}


def test_episode_key() -> None:
    row = {
        "target_season": "s",
        "production_model_id": "p",
        "challenger_model_id": "c",
        "streak_start_gw": 7,
    }
    assert episode_key(row) == "s|p|c|7"


def test_cli_model_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from fplt import cli

    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    seen: dict[str, object] = {}

    def fake_run(data_dir: Path, **kwargs: object) -> object:
        seen.update(kwargs, data_dir=data_dir)
        return run_model_health(
            data_dir,
            config=_cfg(),
            ledger=_ledger(5),
            model_ids=_IDS,
            primary_spec="prod_spec",
            output_dir=kwargs["output_dir"],  # type: ignore[arg-type]
        )

    monkeypatch.setattr(
        "fplt.automation.model_health_report.run_model_health", fake_run
    )
    try:
        cli.main(
            [
                "model-health",
                "--season",
                _SEASON,
                "--from-gw",
                "1",
                "--to-gw",
                "5",
                "--output-dir",
                str(tmp_path / "o"),
            ]
        )
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert "ALERT" in out
    assert "summary.md" in out
    assert seen["season"] == _SEASON
    assert (seen["from_gw"], seen["to_gw"], seen["notify"]) == (1, 5, False)
    assert seen["data_dir"] == tmp_path


def test_cli_model_health_nothing_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from fplt import cli

    monkeypatch.setattr(
        "fplt.automation.model_health_report.run_model_health",
        lambda *_a, **_k: None,
    )
    cli.main(["model-health", "--data-dir", str(tmp_path), "--notify"])
    assert "no scored production rows" in capsys.readouterr().out


def test_predict_post_gw_challengers_calls_and_skips_failures(tmp_path: Path) -> None:
    from fplt.automation.model_health_report import predict_post_gw_challengers
    from fplt.types import GWKey

    calls: list[tuple[str, dict[str, object]]] = []

    def fake_predict(data_dir: Path, name: str, horizon: int, **kw: object) -> Path:
        assert (data_dir, horizon) == (tmp_path, 1)
        calls.append((name, kw))
        if name == "bad":
            raise ValueError("boom")
        return tmp_path / "x.parquet"

    done = predict_post_gw_challengers(
        tmp_path,
        GWKey(_SEASON, 7),
        config=_cfg(post_gw_predict=["bad", "chal_spec"]),
        predict=fake_predict,
    )
    assert done == ("chal_spec",)
    name, kw = calls[1]
    assert name == "chal_spec"
    assert kw["season"] == _SEASON
    assert kw["gw"] == 7
    assert kw["kind"] == "benchmark"
    assert kw["ledger_run_kind"] == "backtest"


def test_predict_post_gw_challengers_default_predictor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.model_health_report import predict_post_gw_challengers
    from fplt.types import GWKey

    seen: list[str] = []
    monkeypatch.setattr(
        "fplt.backtest.predict_live.run_predict",
        lambda _d, name, _h, **_k: seen.append(name) or tmp_path,
    )
    done = predict_post_gw_challengers(
        tmp_path, GWKey(_SEASON, 1), config=_cfg(post_gw_predict=["chal_spec"])
    )
    assert done == ("chal_spec",)
    assert seen == ["chal_spec"]


def test_post_gw_model_health_predicts_each_key_and_boards_each_season(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation import model_health_report as mod
    from fplt.types import GWKey

    predicted: list[GWKey] = []
    boards: list[tuple[str, object]] = []

    def fake_run(_root: Path, **kw: object) -> object:
        boards.append((str(kw["season"]), kw["to_gw"]))
        return None if kw["season"] == "2024-25" else "result"

    monkeypatch.setattr(mod, "run_model_health", fake_run)
    out = mod.post_gw_model_health(
        tmp_path,
        [GWKey(_SEASON, 3), GWKey("2024-25", 38), GWKey(_SEASON, 2)],
        config=_cfg(post_gw_predict=["chal_spec"]),
        predict=lambda _d, _n, _h, **kw: (
            predicted.append(
                GWKey(str(kw["season"]), int(kw["gw"]))  # type: ignore[arg-type]
            )
            or tmp_path
        ),
        notify=False,
    )
    assert predicted == [GWKey("2024-25", 38), GWKey(_SEASON, 2), GWKey(_SEASON, 3)]
    assert boards == [("2024-25", 38), (_SEASON, 3)]
    assert out == ["result"]


def test_post_gw_model_health_default_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation import model_health_report as mod

    monkeypatch.setattr(mod, "run_model_health", lambda *_a, **_k: None)
    assert mod.post_gw_model_health(tmp_path, [], notify=False) == []


def test_committed_config_retro_predicts_lgbm_challenger() -> None:
    from fplt.automation.model_health import load_model_health_config

    cfg = load_model_health_config()
    assert cfg.post_gw_predict == ("lgbm_direct_v2",)
    assert set(cfg.post_gw_predict) <= set(cfg.challengers)

"""Loop #447: ``fplt exp publish`` CLI wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fplt.cli import main
from fplt.data.remote import RemoteError
from fplt.loop import exp_publish_cli
from fplt.settings import get_settings


@pytest.fixture(autouse=True)
def _clear_settings() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _argv(tmp_path: Path) -> list[str]:
    return [
        "exp",
        "publish",
        "exp_1",
        "--spec",
        "blend",
        "--minutes",
        "3.5",
        "--data-dir",
        str(tmp_path),
    ]


def _lab_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FPLT_LAB_BUCKET", "fplt-lab")
    monkeypatch.setenv("FPLT_DATA_BUCKET", "fplt-data")
    monkeypatch.setenv("FPLT_R2_ACCOUNT_ID", "acct")
    monkeypatch.setenv("FPLT_R2_ACCESS_KEY_ID", "key")
    monkeypatch.setenv("FPLT_R2_SECRET_ACCESS_KEY", "secret")
    get_settings.cache_clear()


def test_publish_requires_lab_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("FPLT_LAB_BUCKET", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(_argv(tmp_path))
    assert exc.value.code == 1
    assert "FPLT_LAB_BUCKET" in capsys.readouterr().err


def test_publish_calls_library_with_lab_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _lab_env(monkeypatch)
    seen: dict[str, Any] = {}

    def fake(data_dir: Path, exp_id: str, **kwargs: Any) -> str:
        seen.update(kwargs, data_dir=data_dir, exp_id=exp_id)
        return "exp exp_1 (blend): KEEP"

    monkeypatch.setattr(exp_publish_cli, "publish_experiment", fake)
    main(_argv(tmp_path))
    assert seen["lab"].kind == "lab"
    assert seen["minutes"] == 3.5
    assert seen["spec"] == "blend"
    assert seen["exp_id"] == "exp_1"
    assert "KEEP" in capsys.readouterr().out


@pytest.mark.parametrize("error", [RemoteError("boom"), FileNotFoundError("nf")])
def test_publish_failure_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    _lab_env(monkeypatch)

    def fake(*_: Any, **__: Any) -> str:
        raise error

    monkeypatch.setattr(exp_publish_cli, "publish_experiment", fake)
    with pytest.raises(SystemExit) as exc:
        main(_argv(tmp_path))
    assert exc.value.code == 1

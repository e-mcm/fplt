"""``fplt exp summary`` CLI."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fplt.cli import main
from fplt.data.remote import Remote, RemoteError
from fplt.loop import exp_report_cli
from fplt.settings import get_settings
from tests.unit import test_exp_report as helpers


@pytest.fixture(autouse=True)
def _clear_settings() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_summary_prints_text_and_writes_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    helpers._no_p_experiment(tmp_path)
    out = tmp_path / "out"
    argv = ["exp", "summary", helpers._EXP, "--data-dir", str(tmp_path)]
    main([*argv, "--out", str(out)])
    text = capsys.readouterr().out
    assert text.startswith("REVERT ")
    assert (out / "summary.txt").read_text() == text
    assert "<html" in (out / "report.html").read_text()


def test_summary_pull_uses_lab_remote_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers._no_p_experiment(tmp_path)
    pulled: list[str] = []
    lab = Remote(target="fplt:fplt-lab", kind="lab", env={})
    monkeypatch.setattr(exp_report_cli, "require_lab_remote", lambda _s: lab)

    def fake_pull(_remote: Remote, prefix: str, _dest: Path) -> list[Path]:
        pulled.append(prefix)
        return []

    monkeypatch.setattr(exp_report_cli, "pull", fake_pull)
    main(["exp", "summary", helpers._EXP, "--pull", "--data-dir", str(tmp_path)])
    assert pulled == [f"experiments/exp={helpers._EXP}"]


@pytest.mark.parametrize("error", [RemoteError("boom"), FileNotFoundError("nf")])
def test_summary_errors_exit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def fail(*_: Any, **__: Any) -> Any:
        raise error

    monkeypatch.setattr(exp_report_cli, "require_lab_remote", fail)
    with pytest.raises(SystemExit) as exc:
        main(["exp", "summary", "exp_x", "--pull", "--data-dir", str(tmp_path)])
    assert exc.value.code == 1


def test_summary_unrenderable_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["exp", "summary", "exp_missing", "--data-dir", str(tmp_path)])
    assert exc.value.code == 1
    assert "could not render" in capsys.readouterr().err

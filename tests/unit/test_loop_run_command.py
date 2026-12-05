"""Unit tests for /run-experiment parser, auth, and resolve (#448)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from fplt.loop.run_command import (
    RunCommandError,
    RunCommandPlan,
    fetch_collaborator_permission,
    format_dispatch_reply,
    format_plan_lines,
    may_run_experiment,
    parse_run_experiment_command,
    plan_run_command,
    resolve_run_targets,
)
from fplt.loop.run_command_cli import run_run_command_cli
from tests.unit.test_loop_validate import _payload


def _proposal(folder: Path, name: str) -> Path:
    path = folder / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(_payload(), sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_parse_slug_and_all() -> None:
    assert parse_run_experiment_command("/run-experiment all") == "all"
    assert (
        parse_run_experiment_command("  /run-experiment dc-halflife-long  \n")
        == "dc-halflife-long"
    )
    assert (
        parse_run_experiment_command(
            "please run this\n/run-experiment 2026-27-gw13-dc-twoscale\nthanks"
        )
        == "2026-27-gw13-dc-twoscale"
    )


def test_parse_ignores_non_commands_and_rejects_bad_args() -> None:
    assert parse_run_experiment_command("run something") is None
    assert parse_run_experiment_command("/run-experiment-extra x") is None
    with pytest.raises(RunCommandError, match="requires a target"):
        parse_run_experiment_command("/run-experiment")
    with pytest.raises(RunCommandError, match="invalid"):
        parse_run_experiment_command("/run-experiment ../etc/passwd")


def test_may_run_experiment_owner_or_admin_only() -> None:
    assert may_run_experiment(author_association="OWNER") is True
    assert may_run_experiment(author_association="owner") is True
    assert may_run_experiment(author_association="MEMBER", permission="admin") is True
    assert (
        may_run_experiment(author_association="COLLABORATOR", permission="write")
        is False
    )
    assert may_run_experiment(author_association="CONTRIBUTOR") is False
    assert may_run_experiment(author_association="NONE", permission=None) is False


def test_resolve_all_stem_and_trailing_slug(tmp_path: Path) -> None:
    proposals = tmp_path / "configs" / "experiments" / "proposals"
    a = _proposal(proposals, "2026-27-gw13-dc-halflife-long")
    b = _proposal(proposals, "2026-27-gw13-dc-twoscale")
    _proposal(proposals, "_template")  # ignored by iter_proposal_specs naming

    all_specs = resolve_run_targets("all", proposals_dir=proposals, repo_root=tmp_path)
    assert [p.as_posix() for p in all_specs] == [
        "configs/experiments/proposals/2026-27-gw13-dc-halflife-long.yaml",
        "configs/experiments/proposals/2026-27-gw13-dc-twoscale.yaml",
    ]

    by_stem = resolve_run_targets(a.stem, proposals_dir=proposals, repo_root=tmp_path)
    assert by_stem == [
        Path("configs/experiments/proposals/2026-27-gw13-dc-halflife-long.yaml")
    ]

    by_slug = resolve_run_targets(
        "dc-twoscale", proposals_dir=proposals, repo_root=tmp_path
    )
    assert by_slug == [
        Path("configs/experiments/proposals/2026-27-gw13-dc-twoscale.yaml")
    ]
    assert b.exists()

    with pytest.raises(RunCommandError, match="no proposal"):
        resolve_run_targets("missing", proposals_dir=proposals, repo_root=tmp_path)


def test_plan_ignores_non_owner_without_reply_details(tmp_path: Path) -> None:
    proposals = tmp_path / "proposals"
    _proposal(proposals, "2026-27-gw14-demo")
    plan = plan_run_command(
        "/run-experiment demo",
        author_association="CONTRIBUTOR",
        actor="stranger",
        repo="e-mcm/fplt",
        proposals_dir=proposals,
        repo_root=tmp_path,
        permission="read",
    )
    assert plan == RunCommandPlan(
        target="demo",
        specs=(),
        allowed=False,
        reason="not owner or admin",
    )
    assert format_plan_lines(plan) == [
        "allowed=false",
        "reason=not owner or admin",
    ]


def test_plan_owner_dispatches_and_fetches_admin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposals = tmp_path / "proposals"
    _proposal(proposals, "2026-27-gw14-demo")
    owner = plan_run_command(
        "/run-experiment demo",
        author_association="OWNER",
        actor="e-mcm",
        repo="e-mcm/fplt",
        proposals_dir=proposals,
        repo_root=tmp_path,
    )
    assert owner is not None
    assert owner.allowed is True
    assert [p.as_posix() for p in owner.specs] == ["proposals/2026-27-gw14-demo.yaml"]

    calls: list[tuple[str, str]] = []

    def fetch(repo: str, actor: str) -> str:
        calls.append((repo, actor))
        return "admin"

    admin = plan_run_command(
        "/run-experiment all",
        author_association="MEMBER",
        actor="admin-user",
        repo="e-mcm/fplt",
        proposals_dir=proposals,
        repo_root=tmp_path,
        permission_fetcher=fetch,
    )
    assert admin is not None
    assert admin.allowed is True
    assert calls == [("e-mcm/fplt", "admin-user")]


def test_fetch_collaborator_permission_uses_gh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(argv: list[str], **_kwargs: object) -> SimpleNamespace:
        assert argv[0] == "gh"
        assert "collaborators/alice/permission" in argv[2]
        return SimpleNamespace(returncode=0, stdout="admin\n", stderr="")

    assert fetch_collaborator_permission("o/r", "alice", runner=fake_run) == "admin"

    def missing(_argv: list[str], **_k: object) -> SimpleNamespace:
        raise FileNotFoundError("gh")

    assert fetch_collaborator_permission("o/r", "alice", runner=missing) is None


def test_format_dispatch_reply_lists_urls() -> None:
    text = format_dispatch_reply(
        specs=[Path("configs/experiments/proposals/a.yaml")],
        run_urls=["https://github.com/o/r/actions/runs/1"],
    )
    assert "experiment.yml" in text
    assert "configs/experiments/proposals/a.yaml" in text
    assert "https://github.com/o/r/actions/runs/1" in text


def test_cli_prints_dispatch_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proposals = tmp_path / "proposals"
    _proposal(proposals, "2026-27-gw14-demo")
    args = SimpleNamespace(
        body="/run-experiment demo",
        association="OWNER",
        actor="e-mcm",
        repo="e-mcm/fplt",
        proposals_dir=proposals,
        repo_root=tmp_path,
    )
    run_run_command_cli(args)
    out = capsys.readouterr().out
    assert "allowed=true" in out
    assert "dispatch=proposals/2026-27-gw14-demo.yaml" in out

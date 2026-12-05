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


def test_fetch_permission_nonzero_or_empty_stdout() -> None:
    def bad_code(_argv: list[str], **_k: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout="", stderr="404")

    assert fetch_collaborator_permission("o/r", "bob", runner=bad_code) is None

    def empty_ok(_argv: list[str], **_k: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout="\n", stderr="")

    assert fetch_collaborator_permission("o/r", "bob", runner=empty_ok) is None


def test_resolve_by_absolute_and_relative_paths(tmp_path: Path) -> None:
    proposals = tmp_path / "configs" / "experiments" / "proposals"
    path = _proposal(proposals, "2026-27-gw14-path-demo")
    rel = "configs/experiments/proposals/2026-27-gw14-path-demo.yaml"

    by_abs = resolve_run_targets(
        str(path.resolve()), proposals_dir=proposals, repo_root=tmp_path
    )
    assert by_abs == [Path(rel)]

    by_rel = resolve_run_targets(rel, proposals_dir=proposals, repo_root=tmp_path)
    assert by_rel == [Path(rel)]

    # No repo_root: infer from configs/experiments/proposals layout.
    inferred = resolve_run_targets(rel, proposals_dir=proposals, repo_root=None)
    assert inferred == [Path(rel)]


def test_resolve_outside_repo_root_returns_absolute(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    proposals = repo / "proposals"
    outside = tmp_path / "other" / "2026-27-gw14-out.yaml"
    _proposal(outside.parent, "2026-27-gw14-out")
    resolved = resolve_run_targets(
        str(outside.resolve()), proposals_dir=proposals, repo_root=repo
    )
    assert resolved == [Path(outside.resolve().as_posix())]


def test_plan_malformed_and_non_command(tmp_path: Path) -> None:
    proposals = tmp_path / "proposals"
    _proposal(proposals, "2026-27-gw14-demo")

    ignored = plan_run_command(
        "/run-experiment",
        author_association="NONE",
        actor="stranger",
        repo="e-mcm/fplt",
        proposals_dir=proposals,
        repo_root=tmp_path,
        permission="read",
    )
    assert ignored is not None
    assert ignored.allowed is False

    with pytest.raises(RunCommandError, match="requires a target"):
        plan_run_command(
            "/run-experiment",
            author_association="OWNER",
            actor="e-mcm",
            repo="e-mcm/fplt",
            proposals_dir=proposals,
            repo_root=tmp_path,
        )

    assert (
        plan_run_command(
            "not a command",
            author_association="OWNER",
            actor="e-mcm",
            repo="e-mcm/fplt",
            proposals_dir=proposals,
            repo_root=tmp_path,
        )
        is None
    )


def test_plan_uses_default_permission_fetcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposals = tmp_path / "proposals"
    _proposal(proposals, "2026-27-gw14-demo")
    monkeypatch.setattr(
        "fplt.loop.run_command.fetch_collaborator_permission",
        lambda repo, actor, **_k: "admin",
    )
    plan = plan_run_command(
        "/run-experiment demo",
        author_association="MEMBER",
        actor="admin-user",
        repo="e-mcm/fplt",
        proposals_dir=proposals,
        repo_root=tmp_path,
    )
    assert plan is not None
    assert plan.allowed is True


def test_format_dispatch_reply_empty_and_pending() -> None:
    assert "No specs" in format_dispatch_reply(specs=[], run_urls=[])
    text = format_dispatch_reply(
        specs=[Path("a.yaml"), Path("b.yaml")],
        run_urls=["https://example/1"],
    )
    assert "a.yaml" in text
    assert "https://example/1" in text
    assert "b.yaml" in text
    assert "pending" in text


def test_cli_error_non_command_denied_and_empty_specs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proposals = tmp_path / "proposals"
    _proposal(proposals, "2026-27-gw14-demo")

    with pytest.raises(SystemExit) as exc:
        run_run_command_cli(
            SimpleNamespace(
                body="/run-experiment",
                association="OWNER",
                actor="e-mcm",
                repo="e-mcm/fplt",
                proposals_dir=proposals,
                repo_root=tmp_path,
            )
        )
    assert exc.value.code == 1
    assert "error=" in capsys.readouterr().err

    run_run_command_cli(
        SimpleNamespace(
            body="hello",
            association="OWNER",
            actor="e-mcm",
            repo="e-mcm/fplt",
            proposals_dir=proposals,
            repo_root=None,
        )
    )
    out = capsys.readouterr().out
    assert "allowed=false" in out
    assert "not a /run-experiment command" in out

    run_run_command_cli(
        SimpleNamespace(
            body="/run-experiment demo",
            association="NONE",
            actor="stranger",
            repo="e-mcm/fplt",
            proposals_dir=proposals,
            repo_root=tmp_path,
        )
    )
    denied = capsys.readouterr().out
    assert "allowed=false" in denied
    assert "not owner or admin" in denied

    monkeypatch.setattr(
        "fplt.loop.run_command_cli.plan_run_command",
        lambda *_a, **_k: RunCommandPlan(
            target="demo", specs=(), allowed=True, reason="owner or admin"
        ),
    )
    with pytest.raises(SystemExit) as empty:
        run_run_command_cli(
            SimpleNamespace(
                body="/run-experiment demo",
                association="OWNER",
                actor="e-mcm",
                repo="e-mcm/fplt",
                proposals_dir=None,
                repo_root=tmp_path,
            )
        )
    assert empty.value.code == 1
    assert "no specs resolved" in capsys.readouterr().err


def test_cli_loop_dispatches_run_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.cli import _loop

    proposals = tmp_path / "proposals"
    _proposal(proposals, "2026-27-gw14-demo")
    _loop(
        SimpleNamespace(
            loop_command="run-command",
            body="/run-experiment demo",
            association="OWNER",
            actor="e-mcm",
            repo="e-mcm/fplt",
            proposals_dir=proposals,
            repo_root=tmp_path,
        )
    )
    out = capsys.readouterr().out
    assert "allowed=true" in out
    assert "dispatch=proposals/2026-27-gw14-demo.yaml" in out


def test_register_parser_and_main_wire(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import argparse

    from fplt.cli import main
    from fplt.loop.run_command_cli import register_run_command_parser

    log_flags = argparse.ArgumentParser(add_help=False)
    loop = argparse.ArgumentParser().add_subparsers()
    register_run_command_parser(loop, log_flags)
    parsed = loop.choices["run-command"].parse_args(
        [
            "--body",
            "/run-experiment demo",
            "--association",
            "OWNER",
            "--actor",
            "e-mcm",
            "--repo",
            "e-mcm/fplt",
            "--proposals-dir",
            str(tmp_path / "proposals"),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert parsed.body == "/run-experiment demo"
    assert parsed.association == "OWNER"

    proposals = tmp_path / "proposals"
    _proposal(proposals, "2026-27-gw14-demo")
    monkeypatch.setattr(
        "fplt.utils.logging.configure_logging",
        lambda **_k: None,
    )
    main(
        [
            "loop",
            "run-command",
            "--body",
            "/run-experiment demo",
            "--association",
            "OWNER",
            "--actor",
            "e-mcm",
            "--repo",
            "e-mcm/fplt",
            "--proposals-dir",
            str(proposals),
            "--repo-root",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert "allowed=true" in out
    assert "dispatch=" in out

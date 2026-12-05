"""Scheduled proposer agent: key gate, target, prompt and CLI (B4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fplt.cli import main
from fplt.loop.proposer import (
    PROPOSER_KEY_ENV,
    ProposerTarget,
    build_proposer_prompt,
    existing_proposals,
    latest_proposer_target,
    proposer_key_missing,
)

_REPO = Path(__file__).resolve().parents[2]


def _brief(data: Path, run_id: str, season: str, gw: int) -> None:
    run = data / "runs" / f"run={run_id}"
    run.mkdir(parents=True)
    brief = {
        "season": season,
        "gw": gw,
        "run_id": run_id,
        "gaps": [],
    }
    (run / "brief.json").write_text(json.dumps(brief), encoding="utf-8")
    (run / "brief.md").write_text(f"# {season} GW{gw}\n", encoding="utf-8")


@pytest.mark.parametrize("value", [None, "", "   "])
def test_key_missing_gives_runbook_reason(value: str | None) -> None:
    env = {} if value is None else {PROPOSER_KEY_ENV: value}
    reason = proposer_key_missing(env)
    assert reason is not None
    assert reason.startswith("ANTHROPIC_API_KEY is not set; no proposer agent ran")
    assert "docs/ops-runbook.md: Experiment proposer agent" in reason


def test_key_present_enables() -> None:
    assert proposer_key_missing({PROPOSER_KEY_ENV: "sk-dummy"}) is None


def test_runbook_documents_the_skip() -> None:
    text = (_REPO / "docs" / "ops-runbook.md").read_text(encoding="utf-8")
    assert "Experiment proposer agent" in text
    assert PROPOSER_KEY_ENV in text


def test_latest_target_and_filters(tmp_path: Path) -> None:
    assert latest_proposer_target(tmp_path) is None
    _brief(tmp_path, "r1", "2026-27", 12)
    _brief(tmp_path, "r2", "2026-27", 13)
    latest = latest_proposer_target(tmp_path)
    assert latest == ProposerTarget(season="2026-27", gw=13, run_id="r2")
    assert latest.branch == "bot/proposals-2026-27-gw13"
    assert latest.spec_prefix == "2026-27-gw13-"
    assert latest_proposer_target(tmp_path, season="2026-27", gw=12) == (
        ProposerTarget(season="2026-27", gw=12, run_id="r1")
    )
    with pytest.raises(FileNotFoundError):
        latest_proposer_target(tmp_path, season="2026-27", gw=30)
    with pytest.raises(ValueError, match="gw requires season"):
        latest_proposer_target(tmp_path, gw=12)


def test_existing_proposals_match_only_this_gw(tmp_path: Path) -> None:
    target = ProposerTarget(season="2026-27", gw=13, run_id="r")
    assert existing_proposals(target, tmp_path) == []
    for name in ("2026-27-gw13-b.yaml", "2026-27-gw13-a.yaml", "2026-27-gw14-a.yaml"):
        (tmp_path / name).write_text("x: 1\n", encoding="utf-8")
    (tmp_path / "2026-27-gw13-notes.md").write_text("", encoding="utf-8")
    assert existing_proposals(target, tmp_path) == [
        "2026-27-gw13-a.yaml",
        "2026-27-gw13-b.yaml",
    ]


def test_prompt_points_at_instructions_and_narrows_the_agent() -> None:
    prompt = build_proposer_prompt(
        ProposerTarget(season="2026-27", gw=13, run_id="abc"),
        max_proposals=2,
        data_dir=Path("/d"),
    )
    assert prompt.startswith("Write experiment proposals for 2026-27 GW13.")
    assert "docs/agents/experiment-proposer.md" in prompt
    assert "/d/runs/run=abc/context.md" in prompt
    assert "At most 2 proposals" in prompt
    assert "configs/experiments/proposals/2026-27-gw13-<slug>.yaml" in prompt
    assert "Never edit configs/ops/" in prompt
    assert "Do not run git" in prompt
    assert "fplt exp validate <spec> --open-proposals /d/open-proposals`" in prompt
    assert "`duplicate_content`" in prompt


def _clear_settings() -> None:
    from fplt.settings import get_settings

    get_settings.cache_clear()


def test_cli_skips_without_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(PROPOSER_KEY_ENV, raising=False)
    for argv in (["loop", "proposer", "--gate-only"], ["loop", "proposer"]):
        main(argv)
        out = capsys.readouterr().out
        assert out.startswith("skip=ANTHROPIC_API_KEY is not set")


def test_cli_plans_writes_prompt_and_skips_done_gw(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = tmp_path / "data"
    proposals = tmp_path / "proposals"
    proposals.mkdir()
    monkeypatch.setenv(PROPOSER_KEY_ENV, "sk-dummy")
    monkeypatch.setenv("FPLT_DATA_DIR", str(data))
    _clear_settings()
    base = ["loop", "proposer", "--proposals-dir", str(proposals)]
    try:
        main(["loop", "proposer", "--gate-only"])
        assert capsys.readouterr().out == "enabled=true\n"
        main(base)
        assert capsys.readouterr().out.startswith("skip=no post-GW brief under ")
        _brief(data, "r2", "2026-27", 13)
        prompt = tmp_path / "prompt.md"
        main([*base, "--prompt-out", str(prompt)])
        assert capsys.readouterr().out.splitlines() == [
            "target=2026-27-gw13",
            "run_id=r2",
            "branch=bot/proposals-2026-27-gw13",
        ]
        text = prompt.read_text(encoding="utf-8")
        assert "At most 3 proposals" in text
        assert f"{data / 'runs' / 'run=r2'}/context.md" in text
        (proposals / "2026-27-gw13-x.yaml").write_text("x: 1\n", encoding="utf-8")
        main(base)
        assert capsys.readouterr().out == (
            "skip=2026-27 GW13 already has proposals: 2026-27-gw13-x.yaml\n"
        )
        with pytest.raises(SystemExit) as exited:
            main([*base, "--gw", "13"])
        assert exited.value.code == 1
    finally:
        _clear_settings()

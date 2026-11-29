"""Loop 2: proposal issue body + idempotent open (#442)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fplt.cli import _GhIssueClient, _loop
from fplt.loop.proposals import (
    PROPOSAL_LABEL,
    OpenProposalResult,
    ProposalIssuePayload,
    brief_json_r2_uri,
    build_proposal_issue_body,
    ensure_proposal_issue,
    iter_local_brief_payloads,
    open_local_proposal_issues,
    proposal_issue_title,
    proposal_payload_from_files,
)


class _FakeIssues:
    """In-memory ``IssueClient`` for idempotency tests."""

    def __init__(self, existing: dict[str, int] | None = None) -> None:
        self.existing = dict(existing or {})
        self.created: list[dict[str, Any]] = []
        self._next = 1000 + len(self.existing)

    def find_issue_number(self, title: str) -> int | None:
        return self.existing.get(title)

    def create_issue(
        self, *, title: str, body: str, labels: list[str] | tuple[str, ...]
    ) -> int:
        self._next += 1
        self.created.append({"title": title, "body": body, "labels": list(labels)})
        self.existing[title] = self._next
        return self._next


def _write_brief(
    tmp_path: Path,
    *,
    season: str = "2025-26",
    gw: int = 13,
    run_id: str = "r_20251129T120000Z_abcdef",
    md: str | None = None,
) -> tuple[Path, Path]:
    root = tmp_path / "runs" / f"run={run_id}"
    root.mkdir(parents=True)
    payload = {
        "schema_version": 1,
        "season": season,
        "gw": gw,
        "run_id": run_id,
        "gaps": [],
    }
    json_path = root / "brief.json"
    md_path = root / "brief.md"
    json_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    md_path.write_text(
        md if md is not None else f"# Weekly brief — {season} GW{gw}\n\n_No gaps._\n",
        encoding="utf-8",
    )
    return json_path, md_path


def test_proposal_issue_title_and_body() -> None:
    """Title embeds season+GW; body is brief.md plus brief.json URI."""
    title = proposal_issue_title("2025-26", 13)
    assert title == "2025-26 GW13 experiment proposals"
    uri = brief_json_r2_uri("r_abc")
    assert uri == "r2://fplt-data/runs/run=r_abc/brief.json"
    body = build_proposal_issue_body("# Brief\n\nhello\n", brief_json_uri=uri)
    assert body.startswith("# Brief\n\nhello\n")
    assert "`brief.json`: `r2://fplt-data/runs/run=r_abc/brief.json`" in body
    assert body.endswith("\n")


def test_payload_from_files_and_scan(tmp_path: Path) -> None:
    """Local brief artifacts become labelled payloads; scan dedupes by GW."""
    _write_brief(tmp_path, run_id="r_20251129T110000Z_aaaaaa")
    _write_brief(tmp_path, run_id="r_20251129T120000Z_bbbbbb")
    payloads = iter_local_brief_payloads(tmp_path)
    assert len(payloads) == 1
    payload = payloads[0]
    assert payload.title == "2025-26 GW13 experiment proposals"
    assert payload.labels == (PROPOSAL_LABEL,)
    assert payload.run_id == "r_20251129T120000Z_bbbbbb"
    assert "Weekly brief" in payload.body
    assert payload.brief_json_uri.endswith(f"/runs/run={payload.run_id}/brief.json")


def test_ensure_proposal_issue_is_idempotent() -> None:
    """Second call with the same title skips create (mocked API)."""
    client = _FakeIssues()
    payload = ProposalIssuePayload(
        season="2025-26",
        gw=13,
        title="2025-26 GW13 experiment proposals",
        body="# Brief\n\n---\n\n`brief.json`: `r2://fplt-data/runs/run=r_x/brief.json`\n",
        labels=(PROPOSAL_LABEL,),
        run_id="r_x",
        brief_json_uri="r2://fplt-data/runs/run=r_x/brief.json",
    )
    first = ensure_proposal_issue(client, payload)
    assert first.created is True
    assert first.reason == "created"
    assert first.issue_number is not None
    assert len(client.created) == 1
    second = ensure_proposal_issue(client, payload)
    assert second.created is False
    assert second.reason == "already_exists"
    assert second.issue_number == first.issue_number
    assert len(client.created) == 1


def test_open_local_dry_run_and_filter(tmp_path: Path) -> None:
    """Dry-run skips the API; season/gw filter requires a matching brief."""
    _write_brief(tmp_path, season="2025-26", gw=13)
    _write_brief(
        tmp_path,
        season="2025-26",
        gw=14,
        run_id="r_20251130T120000Z_cccccc",
    )
    client = _FakeIssues()
    dry = open_local_proposal_issues(tmp_path, client, dry_run=True)
    assert len(dry) == 2
    assert all(r.reason == "dry_run" for r in dry)
    assert client.created == []
    created = open_local_proposal_issues(tmp_path, client, season="2025-26", gw=14)
    assert len(created) == 1
    assert created[0].created is True
    assert created[0].title == "2025-26 GW14 experiment proposals"
    with pytest.raises(FileNotFoundError, match="GW99"):
        open_local_proposal_issues(tmp_path, client, season="2025-26", gw=99)


def test_proposal_payload_missing_files(tmp_path: Path) -> None:
    """Missing brief artifacts raise FileNotFoundError."""
    json_path = tmp_path / "brief.json"
    md_path = tmp_path / "brief.md"
    with pytest.raises(FileNotFoundError, match="brief.json"):
        proposal_payload_from_files(brief_json=json_path, brief_md=md_path)
    json_path.write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="brief.md"):
        proposal_payload_from_files(brief_json=json_path, brief_md=md_path)


def test_payload_run_id_fallback_from_folder(tmp_path: Path) -> None:
    """When brief.json omits run_id, the parent ``run=<id>`` folder is used."""
    run_id = "r_20251129T150000Z_fallback"
    root = tmp_path / "runs" / f"run={run_id}"
    root.mkdir(parents=True)
    (root / "brief.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "season": "2025-26",
                "gw": 13,
                "run_id": None,
                "gaps": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "brief.md").write_text("# Brief\n", encoding="utf-8")
    payload = proposal_payload_from_files(
        brief_json=root / "brief.json",
        brief_md=root / "brief.md",
    )
    assert payload.run_id == run_id
    assert run_id in payload.brief_json_uri


def test_payload_missing_run_id_raises(tmp_path: Path) -> None:
    """No run_id in JSON and a non-run parent folder → ValueError."""
    root = tmp_path / "orphan"
    root.mkdir()
    (root / "brief.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "season": "2025-26",
                "gw": 13,
                "run_id": None,
                "gaps": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "brief.md").write_text("# Brief\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no run_id"):
        proposal_payload_from_files(
            brief_json=root / "brief.json",
            brief_md=root / "brief.md",
        )


def test_scan_skips_incomplete_and_other_seasons(tmp_path: Path) -> None:
    """Incomplete brief pairs are skipped; season filter drops other seasons."""
    _write_brief(tmp_path, season="2024-25", gw=1, run_id="r_old_aaaaaa")
    incomplete = tmp_path / "runs" / "run=r_incomplete_bbbbbb"
    incomplete.mkdir(parents=True)
    (incomplete / "brief.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "season": "2025-26",
                "gw": 13,
                "run_id": "r_incomplete_bbbbbb",
                "gaps": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # No brief.md → skipped.
    filtered = iter_local_brief_payloads(tmp_path, season="2025-26")
    assert filtered == []
    all_payloads = iter_local_brief_payloads(tmp_path, season="2024-25")
    assert len(all_payloads) == 1
    assert all_payloads[0].season == "2024-25"


def test_gw_requires_season(tmp_path: Path) -> None:
    """``gw`` without ``season`` is rejected."""
    with pytest.raises(ValueError, match="gw requires season"):
        iter_local_brief_payloads(tmp_path, gw=13)


def test_cli_loop_proposals_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``fplt loop proposals --dry-run`` prints dry_run lines."""
    _write_brief(tmp_path)
    _loop(
        SimpleNamespace(
            loop_command="proposals",
            season="2025-26",
            gw=13,
            data_dir=tmp_path,
            bucket="fplt-data",
            repo=None,
            dry_run=True,
        )
    )
    out = capsys.readouterr().out
    assert "dry_run:" in out
    assert "2025-26 GW13 experiment proposals" in out


def test_cli_loop_proposals_empty_and_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Empty data_dir prints a no-op; missing filtered brief exits 1."""
    _loop(
        SimpleNamespace(
            loop_command="proposals",
            season=None,
            gw=None,
            data_dir=tmp_path,
            bucket="fplt-data",
            repo=None,
            dry_run=True,
        )
    )
    assert "no local briefs found" in capsys.readouterr().out
    with pytest.raises(SystemExit) as excinfo:
        _loop(
            SimpleNamespace(
                loop_command="proposals",
                season="2025-26",
                gw=99,
                data_dir=tmp_path,
                bucket="fplt-data",
                repo=None,
                dry_run=True,
            )
        )
    assert excinfo.value.code == 1
    assert "GW99" in capsys.readouterr().err


def test_gh_issue_client_parses_list_and_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_GhIssueClient`` maps ``gh`` JSON / URL output without the network."""
    calls: list[list[str]] = []

    def _fake_run(
        argv: list[str],
        *,
        check: bool = False,
        capture_output: bool = False,
        text: bool | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del check, capture_output, text, kwargs
        calls.append([str(a) for a in argv])
        if argv[1:3] == ["issue", "list"]:
            payload = [
                {"number": 7, "title": "other"},
                {"number": 9, "title": "2025-26 GW13 experiment proposals"},
            ]
            return SimpleNamespace(stdout=json.dumps(payload), returncode=0)
        if argv[1:3] == ["issue", "create"]:
            return SimpleNamespace(
                stdout="https://github.com/e-mcm/fplt/issues/42\n",
                returncode=0,
            )
        raise AssertionError(argv)

    monkeypatch.setattr("fplt.cli.run_command", _fake_run)
    client = _GhIssueClient(repo="e-mcm/fplt")
    assert client.find_issue_number("2025-26 GW13 experiment proposals") == 9
    assert client.find_issue_number("missing") is None
    number = client.create_issue(
        title="2025-26 GW14 experiment proposals",
        body="body",
        labels=[PROPOSAL_LABEL],
    )
    assert number == 42
    assert any("--repo" in c for c in calls)


def test_open_proposal_result_fields() -> None:
    """OpenProposalResult is a frozen dataclass used by the CLI printer."""
    result = OpenProposalResult(
        title="t",
        created=False,
        issue_number=3,
        reason="already_exists",
    )
    assert result.issue_number == 3

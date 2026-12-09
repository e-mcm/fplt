"""One experiment register: schema, migration and readers (model review B2c)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fplt.automation.governance import (
    check_production_governance,
    resolve_promote_eval_verdict,
)
from fplt.backtest.experiment_register import (
    default_experiment_register_path,
    idea_register_view,
    load_experiment_register,
    migrate_registers,
    with_idea_rows,
    write_experiment_register,
)
from fplt.backtest.results_registry import (
    ResultsRegistry,
    load_results_registry,
    provisional_entries,
    results_registry_view,
)
from fplt.loop.ideas import load_idea_register
from fplt.schemas.experiment_register import (
    WRITTEN_TO_STATUS,
    ExperimentRecord,
    ExperimentRegister,
    WrittenCall,
)
from fplt.schemas.loop_ideas import IdeaRegister
from scripts import migrate_registers as migrate_script
from tests.proposal_inputs import install_shared_parses


@pytest.fixture(autouse=True)
def _shared_register_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse one parse of the committed experiment register."""
    install_shared_parses(monkeypatch)


# Byte copy of configs/evals/results/registry.yaml as it stood before B2c.
_V1_RESULTS = Path(__file__).parents[1] / "fixtures" / "registers"
_V1_RESULTS = _V1_RESULTS / "results_registry_v1.yaml"
_CALL = {"date": "2026-11-23", "path": "modelspec", "verdict": "drop"}


def _v1() -> dict[str, Any]:
    return yaml.safe_load(_V1_RESULTS.read_text(encoding="utf-8"))


def _idea(idea_id: str, **extra: Any) -> dict[str, Any]:
    return {"idea_id": idea_id, "hypothesis": "h", "spec": f"{idea_id}.yaml", **extra}


# --- migration on the real registry -------------------------------------------


def test_committed_register_is_the_migrated_v1_registry() -> None:
    """The committed register starts with exactly the migration of the v1 files.

    Records appended after the migration (new written calls, synced ideas)
    follow the migrated prefix; they must not be blocked by this check.
    """
    migrated = migrate_registers(_v1(), {"schema_version": 1, "ideas": []})
    committed = load_experiment_register()
    assert len(migrated.entries) == len(_v1()["entries"]) == 17
    assert committed.entries[: len(migrated.entries)] == migrated.entries


def test_written_calls_survive_migration_unchanged() -> None:
    """Every v1 entry reads back field for field through the results view."""
    before = ResultsRegistry.model_validate(_v1())
    v1_ids = {e.id for e in before.entries}
    after = load_results_registry()
    assert [e for e in after.entries if e.id in v1_ids] == before.entries
    # Calls written after the migration may add provisional entries.
    assert {e.id for e in provisional_entries(after) if e.id in v1_ids} == {
        e.id for e in provisional_entries(before)
    }


def test_governance_resolves_every_cited_id_to_the_same_verdict() -> None:
    """Hard requirement (B2c): the production gate reads the same verdicts."""
    before = {e.id: e.verdict for e in ResultsRegistry.model_validate(_v1()).entries}
    after = {run_id: resolve_promote_eval_verdict(run_id) for run_id in before}
    assert after == before
    # The only promote-eval-run id cited in a PR so far (#653).
    assert after["dc_layered_v4_native_production"] == "keep"


@pytest.mark.parametrize(
    ("run_id", "passed"),
    [("dc_layered_v4_native_production", True), ("dc_layered_v4_native", False)],
)
def test_production_gate_on_the_migrated_register(run_id: str, passed: bool) -> None:
    result = check_production_governance(
        changed_paths=["configs/ops/production.yaml"],
        base_production_yaml="models:\n  - prod_a\n",
        head_production_yaml="models:\n  - prod_b\n",
        base_model_specs={},
        head_model_specs={},
        pr_body=f"Flip.\n\npromote-eval-run: {run_id}\n",
    )
    assert result.passed is passed, result.reasons


def test_migration_status_follows_the_written_verdict() -> None:
    v1_ids = {entry["id"] for entry in _v1()["entries"]}
    register = load_experiment_register()
    for record in register.entries:
        if record.id not in v1_ids:
            continue  # appended after the migration
        assert record.written is not None
        assert record.status == WRITTEN_TO_STATUS[record.written.verdict]
        assert record.spec is None
    assert set(WRITTEN_TO_STATUS) == {
        "keep",
        "tune",
        "drop",
        "inconclusive",
        "inert",
        "blocked",
        "aborted",
    }


def test_migrate_merges_ideas_and_calls() -> None:
    results = {
        "description": "d",
        "entries": [
            {"id": "shared", **_CALL, "experiment_id": "exp_call"},
            {"id": "call_only", **_CALL, "experiment_id": "exp_2"},
        ],
    }
    ideas = {
        "schema_version": 1,
        "ideas": [_idea("shared", status="running", experiment_id="exp_idea")],
    }
    register = migrate_registers(results, ideas)
    shared, call_only = register.entries
    assert register.description == "d"
    # The idea keeps its own status and experiment id; the call attaches.
    assert (shared.status, shared.experiment_id) == ("running", "exp_idea")
    assert shared.written is not None
    assert shared.written.verdict == "drop"
    assert (call_only.status, call_only.experiment_id) == ("revert", "exp_2")
    assert migrate_registers({"entries": []}).entries == []


# --- schema ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"id": "x"}, "needs a spec"),
        ({"id": "x", "spec": "x.yaml"}, "needs a hypothesis"),
        ({"id": "a b", "written": _CALL}, "slug"),
        (
            {"id": "x", "written": {**_CALL, "provisional": True}},
            "provisional_reason",
        ),
        (
            {"id": "x", "written": {**_CALL, "provisional_reason": "why"}},
            "requires provisional: true",
        ),
    ],
)
def test_record_validation(payload: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        ExperimentRecord.model_validate(payload)


def test_register_version_and_unique_ids() -> None:
    with pytest.raises(ValidationError, match="migrate with"):
        ExperimentRegister.model_validate({"schema_version": 1, "entries": []})
    row = {"id": "x", "written": _CALL}
    with pytest.raises(ValidationError, match="duplicate register id"):
        ExperimentRegister.model_validate({"entries": [row, row]})
    call = WrittenCall.model_validate(
        {**_CALL, "provisional": True, "provisional_reason": "r"}
    )
    assert call.provisional


# --- readers / writer -----------------------------------------------------------


def _mixed() -> ExperimentRegister:
    return ExperimentRegister.model_validate(
        {
            "entries": [
                {"id": "call", "status": "revert", "written": _CALL},
                {"id": "idea", "hypothesis": "h", "spec": "i.yaml"},
                {
                    "id": "both",
                    "hypothesis": "h2",
                    "spec": "b.yaml",
                    "status": "keep",
                    "written": {**_CALL, "verdict": "keep"},
                },
            ]
        }
    )


def test_views_split_ideas_and_written_calls() -> None:
    register = _mixed()
    ideas = idea_register_view(register)
    assert [e.idea_id for e in ideas.ideas] == ["idea", "both"]
    results = results_registry_view(register)
    assert [(e.id, e.verdict) for e in results.entries] == [
        ("call", "drop"),
        ("both", "keep"),
    ]
    with pytest.raises(ValidationError, match="at least 1"):
        results_registry_view(ExperimentRegister())


def test_with_idea_rows_updates_ideas_and_keeps_calls() -> None:
    register = _mixed()
    ideas = idea_register_view(register)
    moved = IdeaRegister(
        ideas=[
            ideas.ideas[0].model_copy(update={"status": "queued"}),
            ideas.ideas[1],
        ]
    )
    updated = with_idea_rows(register, moved)
    assert [r.status for r in updated.entries] == ["revert", "queued", "keep"]
    assert updated.entries[0] == register.entries[0]
    assert updated.entries[2].written == register.entries[2].written
    # A seeded idea row (B4) without a record is appended as a new record.
    seeded = IdeaRegister(
        ideas=[ideas.ideas[0].model_copy(update={"idea_id": "z", "status": "queued"})]
    )
    grown = with_idea_rows(register, seeded)
    assert [r.id for r in grown.entries] == ["call", "idea", "both", "z"]
    assert grown.entries[:3] == register.entries
    new = grown.entries[3]
    assert (new.spec, new.hypothesis, new.status) == ("i.yaml", "h", "queued")
    assert new.written is None


def test_write_round_trips_and_keeps_the_header(tmp_path: Path) -> None:
    path = tmp_path / "register.yaml"
    path.write_text("# keep me\nschema_version: 2\nentries: []\n", encoding="utf-8")
    register = _mixed()
    write_experiment_register(register, path)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# keep me\nschema_version: 2\n")
    # Defaults (status proposed, base production, provisional false) are omitted.
    assert "base:" not in text
    assert "provisional" not in text
    assert load_experiment_register(path) == register
    assert load_idea_register(path).ideas == idea_register_view(register).ideas
    fresh = tmp_path / "fresh.yaml"
    write_experiment_register(register, fresh)
    assert fresh.read_text(encoding="utf-8").startswith("schema_version: 2\n")


def test_load_errors(tmp_path: Path) -> None:
    assert default_experiment_register_path().name == "register.yaml"
    with pytest.raises(FileNotFoundError, match="experiment register not found"):
        load_experiment_register(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("entries: [\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_experiment_register(bad)
    bad.write_text("- a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_experiment_register(bad)


# --- one-off script ---------------------------------------------------------------


def test_migrate_script_writes_the_committed_register(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ideas = tmp_path / "register.yaml"
    ideas.write_text("# header\nschema_version: 1\nideas: []\n", encoding="utf-8")
    code = migrate_script.main(["--results", str(_V1_RESULTS), "--ideas", str(ideas)])
    assert code == 0
    assert "wrote 17 record(s)" in capsys.readouterr().out
    written = load_experiment_register(ideas).entries
    assert written == load_experiment_register().entries[: len(written)]
    assert ideas.read_text(encoding="utf-8").startswith("# header\n")
    # Running again on the migrated (v2) file refuses.
    out = tmp_path / "out.yaml"
    assert migrate_script.main(["--ideas", str(ideas), "--out", str(out)]) == 1
    assert not out.exists()
    with pytest.raises(ValueError, match="mapping"):
        migrate_script._mapping(_write(tmp_path / "list.yaml", "- x\n"))


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path

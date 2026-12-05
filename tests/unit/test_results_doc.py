"""Generated results tables in docs/results.md (model review B2c)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fplt.backtest.experiment_register import load_experiment_register
from fplt.backtest.results_doc import (
    BEGIN_MARKER,
    END_MARKER,
    _eval_spec_link,
    default_results_doc_path,
    render_results_tables,
    splice_generated,
)
from fplt.schemas.experiment_register import ExperimentRegister
from scripts import render_results as render_script

_CALL = {"date": "2026-11-23", "path": "modelspec", "verdict": "drop"}
_SKELETON = f"# Results\n\nIntro.\n\n{BEGIN_MARKER}\nold\n{END_MARKER}\n\nOutro.\n"


def test_committed_results_doc_matches_the_register() -> None:
    """Drift test: docs/results.md is the rendering of the committed register."""
    doc = default_results_doc_path().read_text(encoding="utf-8")
    generated = render_results_tables(load_experiment_register())
    assert splice_generated(doc, generated) == doc, (
        "docs/results.md is stale; run uv run python scripts/render_results.py"
    )


def test_committed_doc_lists_every_written_call_and_is_linked() -> None:
    doc = default_results_doc_path().read_text(encoding="utf-8")
    register = load_experiment_register()
    for record in register.entries:
        if record.written is not None:
            assert f"| `{record.id}` |" in doc
    assert "| `dc_layered_v4_native_production` | 2026-12-04 | FDB-293 |" in doc
    assert "**keep** (provisional)" in doc
    readme = (default_results_doc_path().parent / "README.md").read_text("utf-8")
    assert "(results.md)" in readme


def _register(tmp_docs: Path) -> ExperimentRegister:
    (tmp_docs / "archive").mkdir(parents=True)
    (tmp_docs / "archive" / "a.md").write_text("x", encoding="utf-8")
    return ExperimentRegister.model_validate(
        {
            "entries": [
                {
                    "id": "full",
                    "status": "keep",
                    "written": {
                        **_CALL,
                        "task": "FDB-1",
                        "verdict": "keep",
                        "provisional": True,
                        "provisional_reason": "later check | failed\nhere",
                        "eval_spec": "x_ab",
                        "control": "c",
                        "treatment": "t",
                        "store_doc": "archive/a.md",
                        "windows": [
                            {
                                "role": "primary",
                                "seasons": ["2024-25"],
                                "from_gw": 1,
                                "to_gw": 19,
                            },
                            {"role": "combined", "seasons": ["2024-25", "2025-26"]},
                            {"role": "partial", "from_gw": 5},
                        ],
                    },
                },
                {
                    "id": "bare",
                    "status": "revert",
                    "written": {**_CALL, "control": "only", "store_doc": "gone.md"},
                },
                {
                    "id": "none",
                    "status": "rejected",
                    "written": {
                        **_CALL,
                        "path": "decision_policy",
                        "verdict": "aborted",
                    },
                },
                {
                    "id": "idea",
                    "hypothesis": "h",
                    "spec": "i.yaml",
                    "status": "revert",
                    "experiment_id": "exp_1",
                    "decided_at": datetime(2026, 12, 1, 9, tzinfo=UTC),
                    "reason": "worse",
                },
                {"id": "fresh", "hypothesis": "h", "spec": "f.yaml"},
            ]
        }
    )


def test_eval_spec_link_prefers_live_proposal(tmp_path: Path) -> None:
    """Migrated A/Bs (#463) link to proposals/ when the EvalSpec YAML is gone."""
    proposals = tmp_path / "configs" / "experiments" / "proposals"
    proposals.mkdir(parents=True)
    (proposals / "moved_ab.yaml").write_text("hypothesis: x\n", encoding="utf-8")
    evals = tmp_path / "configs" / "evals"
    evals.mkdir(parents=True)
    (evals / "kept_ab.yaml").write_text("name: kept_ab\n", encoding="utf-8")
    assert _eval_spec_link("moved_ab", repo_root=tmp_path) == (
        "[`moved_ab`](../configs/experiments/proposals/moved_ab.yaml)"
    )
    assert _eval_spec_link("kept_ab", repo_root=tmp_path) == (
        "[`kept_ab`](../configs/evals/kept_ab.yaml)"
    )
    assert _eval_spec_link("missing_ab", repo_root=tmp_path) == (
        "[`missing_ab`](../configs/evals/missing_ab.yaml)"
    )


def test_render_tables(tmp_path: Path) -> None:
    text = render_results_tables(_register(tmp_path), docs_root=tmp_path)
    assert "3 written call(s): 1 aborted, 1 drop, 1 keep." in text
    full, bare, none = (line for line in text.splitlines() if "| 2026-11-23 |" in line)
    assert full == (
        "| `full` | 2026-11-23 | FDB-1 | **keep** (provisional) "
        "| [`x_ab`](../configs/evals/x_ab.yaml) | `c` → `t` "
        "| primary: 2024-25 GW1–19<br>combined: 2024-25, 2025-26<br>partial: ? GW5–? "
        "| [archive/a.md](archive/a.md) |"
    )
    assert bare == (
        "| `bare` | 2026-11-23 | — | **drop** | modelspec | `only` | — "
        "| `gone.md` (missing) |"
    )
    assert none == (
        "| `none` | 2026-11-23 | — | **aborted** | decision_policy | — | — | — |"
    )
    # Pipes and newlines in free text cannot break the table or list.
    assert "- `full`: later check \\| failed here" in text
    assert "| `idea` | **revert** | `i.yaml` | exp_1 | 2026-12-01 | worse |" in text
    assert "| `fresh` | **proposed** | `f.yaml` | — | — | — |" in text
    assert text.endswith("\n")


def test_render_empty_register() -> None:
    text = render_results_tables(ExperimentRegister())
    assert "0 written call(s): none." in text
    assert "| Experiment |" not in text
    assert "### Provisional calls\n\nNone." in text
    assert text.endswith("No idea rows yet.\n")


def test_splice_replaces_only_the_generated_block() -> None:
    out = splice_generated(_SKELETON, "NEW\n")
    assert out == (
        f"# Results\n\nIntro.\n\n{BEGIN_MARKER}\n\nNEW\n\n{END_MARKER}\n\nOutro.\n"
    )
    assert splice_generated(out, "NEW\n") == out  # idempotent


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        ("no markers", "exactly one"),
        (f"{BEGIN_MARKER}{BEGIN_MARKER}{END_MARKER}", "exactly one"),
        (f"{END_MARKER}\n{BEGIN_MARKER}", "before BEGIN"),
    ],
)
def test_splice_rejects_bad_markers(doc: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        splice_generated(doc, "x")


def test_script_writes_then_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "results.md"
    doc.write_text(_SKELETON, encoding="utf-8")
    assert render_script.main(["--doc", str(doc), "--check"]) == 1
    assert "is stale" in capsys.readouterr().err
    assert doc.read_text(encoding="utf-8") == _SKELETON  # --check writes nothing
    assert render_script.main(["--doc", str(doc)]) == 0
    assert "wrote" in capsys.readouterr().out
    assert "### Written calls" in doc.read_text(encoding="utf-8")
    assert doc.read_text(encoding="utf-8").endswith("Outro.\n")
    assert render_script.main(["--doc", str(doc), "--check"]) == 0
    assert "up to date" in capsys.readouterr().out


def test_every_committed_store_doc_exists() -> None:
    """Regression: two migrated calls linked write-ups that never existed.

    ``dynamic_covariate_ratings`` named ``dynamic-covariate-ratings-promote.md``
    and ``dc_layered_v4_native`` named ``native-mc-l6-equivalence.md``; both
    rendered as ``(missing)`` on ``docs/results.md``.
    """
    docs_root = Path(__file__).resolve().parents[2] / "docs"
    missing = [
        (record.id, record.written.store_doc)
        for record in load_experiment_register().entries
        if record.written is not None
        and record.written.store_doc
        and not (docs_root / record.written.store_doc).is_file()
    ]
    assert missing == []

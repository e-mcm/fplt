"""Tests for approve-as-challenger builders and promotion-weeks (#453)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.automation.governance import (
    PRODUCTION_RELPATH,
    check_production_governance,
    model_spec_relpath,
    resolve_promote_eval_verdict,
)
from fplt.loop.challenger import (
    CHALLENGER_LINE,
    apply_challenger_to_production,
    build_challenger_pr_body,
    build_challenger_pr_bundle,
    build_challenger_pr_title,
    build_gh_pr_create_argv,
    check_promotion_weeks,
    winning_treatment_arm,
)
from fplt.schemas.manifests import ExperimentArm, ExperimentManifest, ExperimentWindow

_TS = datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)
_REPO_PROD = Path("configs/ops/production.yaml").read_text(encoding="utf-8")
_SPEC_V1 = "name: dc_layered_v4_native\nkind: foo\n"


def _manifest(*, exp_id: str = "exp_keep_1") -> ExperimentManifest:
    return ExperimentManifest(
        experiment_id=exp_id,
        flavour="comparison",
        question="Does blend beat control?",
        arms=[
            ExperimentArm(
                arm="control",
                role="control",
                spec_hash="a" * 64,
                spec_label="dc_layered_v4_native",
            ),
            ExperimentArm(
                arm="blend",
                role="treatment",
                spec_hash="b" * 64,
                spec_label="dc_blend_v1",
            ),
        ],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=10)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
    )


def test_pr_body_and_diff_builder() -> None:
    bundle = build_challenger_pr_bundle(_manifest(), _REPO_PROD)
    assert CHALLENGER_LINE in bundle.production_yaml
    assert "dc_blend_v1" in bundle.production_yaml
    assert bundle.spec_label == "dc_blend_v1"
    assert "promote-eval-run: exp_keep_1" in bundle.body
    assert bundle.title == build_challenger_pr_title("exp_keep_1")
    assert "exp_keep_1" in bundle.branch_name

    replaced = apply_challenger_to_production(
        bundle.production_yaml, spec_label="dc_blend_v2"
    )
    assert replaced.count(f"line: {CHALLENGER_LINE}") == 1
    assert "dc_blend_v2" in replaced

    argv = build_gh_pr_create_argv(title=bundle.title, body=bundle.body)
    assert argv[:3] == ["gh", "pr", "create"]
    assert "--title" in argv
    assert bundle.title in argv


def test_winning_arm_requires_treatment() -> None:
    bare = ExperimentManifest(
        experiment_id="exp_ctrl_only",
        flavour="comparison",
        question="control only?",
        arms=[
            ExperimentArm(
                arm="control",
                role="control",
                spec_hash="a" * 64,
                spec_label="dc_layered_v4_native",
            )
        ],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=5)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
    )
    with pytest.raises(ValueError, match="treatment"):
        winning_treatment_arm(bare)


def test_governance_accepts_challenger_with_experiment_keep(
    tmp_path: Path,
) -> None:
    head = apply_challenger_to_production(_REPO_PROD, spec_label="dc_blend_v1")
    exp = tmp_path / "experiments" / "exp=exp_keep_1" / "results"
    exp.mkdir(parents=True)
    (exp / "verdict.json").write_text(
        '{"overall":"keep","gates":[],"computed_at":"2026-11-26T12:00:00Z"}',
        encoding="utf-8",
    )
    assert resolve_promote_eval_verdict("exp_keep_1", data_dir=tmp_path) == "keep"

    body = build_challenger_pr_body(
        "exp_keep_1",
        question="Does blend beat control?",
        spec_label="dc_blend_v1",
    )
    ok = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=_REPO_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_layered_v4_native"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_layered_v4_native"): _SPEC_V1},
        pr_body=body,
        data_dir=tmp_path,
    )
    assert ok.passed
    assert PRODUCTION_RELPATH in ok.gated_paths

    bad = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=_REPO_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_layered_v4_native"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_layered_v4_native"): _SPEC_V1},
        pr_body="No promote-eval link.",
        data_dir=tmp_path,
    )
    assert not bad.passed


def test_promotion_weeks_chips_and_ex_chips() -> None:
    rows: list[dict[str, object]] = []
    for chip_adjusted in (False, True):
        for gw in range(1, 7):
            rows.append(
                {
                    "line": CHALLENGER_LINE,
                    "model_id": "dc_blend_v1",
                    "season": "2025-26",
                    "gw": gw,
                    "gw_kind": "normal",
                    "chip_adjusted": chip_adjusted,
                    "chip": None,
                    "wildcard_active": False,
                    "realised_points": 50 + gw,
                    "primary_points": 50,
                    "weekly_diff": 1,
                    "cumulative_diff": gw,
                    "ci_lo": None,
                    "ci_hi": None,
                    "n_gw": gw,
                }
            )
    frame = pl.DataFrame(rows)
    ready = check_promotion_weeks(frame, min_weeks=6)
    assert ready.ready
    assert ready.weeks_chips == 6
    assert ready.weeks_ex_chips == 6

    bad_rows = list(rows)
    for i, row in enumerate(bad_rows):
        if row["gw"] == 3 and row["chip_adjusted"] is False:
            bad_rows[i] = {**row, "weekly_diff": -2}
    not_ready = check_promotion_weeks(pl.DataFrame(bad_rows), min_weeks=6)
    assert not not_ready.ready
    assert not_ready.weeks_chips == 3  # gws 4,5,6 trailing
    assert any("chips:" in r for r in not_ready.reasons)

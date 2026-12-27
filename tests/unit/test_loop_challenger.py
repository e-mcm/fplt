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
    build_challenger_line_yaml,
    build_challenger_pr_body,
    build_challenger_pr_bundle,
    build_challenger_pr_title,
    build_gh_pr_create_argv,
    check_promotion_weeks,
    is_challenger_line_name,
    preferred_arm_from_screen,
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


def test_winning_arm_preferred_and_missing() -> None:
    manifest = _manifest()
    assert winning_treatment_arm(manifest, preferred_arm="blend").arm == "blend"
    with pytest.raises(ValueError, match="missing from manifest"):
        winning_treatment_arm(manifest, preferred_arm="nope")


def test_preferred_arm_from_screen_branches() -> None:
    assert preferred_arm_from_screen(pl.DataFrame()) is None
    assert preferred_arm_from_screen(pl.DataFrame({"x": [1]})) is None
    ctrl_only = pl.DataFrame({"arm": ["control"]})
    assert preferred_arm_from_screen(ctrl_only) is None
    # No stage2_selected column: first treatment wins.
    plain = pl.DataFrame({"arm": ["control", "a", "b"]})
    assert preferred_arm_from_screen(plain) == "a"
    # stage2_selected picks the flagged arm, not the first.
    selected = pl.DataFrame(
        {
            "arm": ["control", "a", "b"],
            "stage2_selected": [False, False, True],
        }
    )
    assert preferred_arm_from_screen(selected) == "b"
    # Nothing selected falls back to the first treatment.
    none_sel = selected.with_columns(pl.lit(False).alias("stage2_selected"))
    assert preferred_arm_from_screen(none_sel) == "a"
    # A baseline readout row is never the fallback, even when it sorts first.
    with_baseline = pl.DataFrame(
        {
            "arm": ["control", "a_baseline", "treatment"],
            "stop_reason": ["control", "baseline", "stage1_fail"],
            "stage2_selected": [False, False, False],
        }
    )
    assert preferred_arm_from_screen(with_baseline) == "treatment"
    only_baseline = with_baseline.filter(pl.col("arm") != "treatment")
    assert preferred_arm_from_screen(only_baseline) is None


def test_winning_arm_refuses_a_baseline() -> None:
    manifest = _manifest()
    baseline = ExperimentArm(
        arm="older", role="baseline", spec_hash="d" * 64, spec_label="dc_old_v1"
    )
    dose = ExperimentArm(
        arm="dose", role="dose", spec_hash="e" * 64, spec_label="dc_dose_v1"
    )
    with_extras = manifest.model_copy(update={"arms": [*manifest.arms, baseline, dose]})
    with pytest.raises(ValueError, match="baseline"):
        winning_treatment_arm(with_extras, preferred_arm="older")
    assert winning_treatment_arm(with_extras, preferred_arm="dose").arm == "dose"


def test_bundle_uses_screen_selected_arm() -> None:
    manifest = _manifest()
    screen = pl.DataFrame({"arm": ["control", "blend"]})
    bundle = build_challenger_pr_bundle(manifest, _REPO_PROD, screen=screen)
    assert bundle.spec_label == "dc_blend_v1"


def test_bundle_prefers_the_verdict_arm_over_the_screen() -> None:
    """The screen flags every stage-2 arm; only the verdict names the winner."""
    base = _manifest()
    dose = base.arms[1].model_copy(
        update={"arm": "dose", "role": "dose", "spec_label": "dc_dose_v1"}
    )
    manifest = base.model_copy(update={"arms": [*base.arms, dose]})
    screen = pl.DataFrame(
        {
            "arm": ["control", "blend", "dose"],
            "stage2_selected": [False, True, True],
        }
    )
    bundle = build_challenger_pr_bundle(
        manifest, _REPO_PROD, screen=screen, selected_arm="dose"
    )
    assert bundle.spec_label == "dc_dose_v1"
    assert "spec: dc_dose_v1" in bundle.production_yaml


def test_build_challenger_line_yaml_validation() -> None:
    line = build_challenger_line_yaml("  spec_x ", horizon=5)
    assert line == (
        "  - {line: challenger_h3, spec: spec_x, horizon: 5, "
        "role: candidate, squad_mode: virtual}\n"
    )
    with pytest.raises(ValueError, match="non-blank"):
        build_challenger_line_yaml("   ")
    with pytest.raises(ValueError, match="horizon"):
        build_challenger_line_yaml("x", horizon=0)


def test_apply_challenger_fallback_and_error() -> None:
    no_anchor = (
        "lines:\n"
        "  - {line: v4_h3, role: primary}\n"
        "  - {line: v4_h5, spec: a, role: candidate}\n"
        "  - {line: v4_h7, spec: b, role: candidate}\n"
        "other: 1\n"
    )
    out = apply_challenger_to_production(no_anchor, spec_label="s")
    lines = out.splitlines()
    # Inserted directly after the last candidate line, before other keys.
    assert "line: v4_h7" in lines[3]
    assert "line: challenger_h3, spec: s" in lines[4]
    assert lines[5] == "other: 1"
    with pytest.raises(ValueError, match="could not locate"):
        apply_challenger_to_production("lines:\n  - {line: v4_h3}\n", spec_label="s")


def test_apply_challenger_replaces_existing_in_place() -> None:
    once = apply_challenger_to_production(_REPO_PROD, spec_label="one")
    twice = apply_challenger_to_production(once, spec_label="two")
    assert "spec: one" not in twice
    assert twice.count("line: challenger_h3") == 1


def test_gh_pr_create_argv_validation_and_repo() -> None:
    with pytest.raises(ValueError, match="non-blank"):
        build_gh_pr_create_argv(title="  ", body="b")
    argv = build_gh_pr_create_argv(title="t", body="b", repo=" o/r ", base="dev")
    assert argv[-2:] == ["--repo", "o/r"]
    assert argv[argv.index("--base") + 1] == "dev"
    blank = build_gh_pr_create_argv(title="t", body="b", repo="  ")
    assert "--repo" not in blank


def _comparison(diffs: dict[bool, list[int]]) -> pl.DataFrame:
    rows = [
        {
            "line": CHALLENGER_LINE,
            "season": "2025-26",
            "gw": gw,
            "chip_adjusted": chip,
            "weekly_diff": d,
        }
        for chip, ds in diffs.items()
        for gw, d in enumerate(ds, start=1)
    ]
    return pl.DataFrame(rows)


def test_promotion_weeks_empty_and_invalid_min() -> None:
    empty = check_promotion_weeks(pl.DataFrame(), min_weeks=2)
    assert not empty.ready
    assert empty.reasons == ("line comparison is empty",)
    assert empty.weeks_chips == 0
    with pytest.raises(ValueError, match="min_weeks"):
        check_promotion_weeks(pl.DataFrame(), min_weeks=0)


def test_promotion_weeks_default_min_from_loop_config() -> None:
    from fplt.loop.config import load_loop_config

    required = load_loop_config().promotion_min_weeks
    res = check_promotion_weeks(_comparison({False: [1], True: [1]}))
    assert res.min_weeks == required
    assert res.ready == (required <= 1)


def test_promotion_weeks_missing_chip_side_reports_reason() -> None:
    res = check_promotion_weeks(_comparison({False: [1, 1, 1]}), min_weeks=2)
    assert not res.ready
    assert res.weeks_chips == 3
    assert res.weeks_ex_chips == 0
    assert any(r.startswith("ex-chips:") for r in res.reasons)
    assert not any(r.startswith("chips:") for r in res.reasons)


def test_is_challenger_line_name() -> None:
    assert is_challenger_line_name(" challenger_h3 ")
    assert is_challenger_line_name("challenger_h5")
    assert not is_challenger_line_name("v4_h3")

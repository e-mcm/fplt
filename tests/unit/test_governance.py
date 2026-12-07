"""ops-09 production model governance CI check."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from fplt.automation.governance import (
    ALIASES_RELPATH,
    LOCK_RELPATH,
    PRODUCTION_RELPATH,
    GovernanceResult,
    IdentityFiles,
    check_git_production_governance,
    check_production_governance,
    extract_promote_eval_runs,
    model_spec_relpath,
    parse_production_models,
    resolve_promote_eval_verdict,
)

_PROD = """\
models:
  - dc_prod_v1
plan_horizon: 3
pipeline:
  data:
    sources:
      odds_capture: false
      fplcache: false
      api_football_injuries: true
    capture_checkpoint: T-90m
  model: dc_prod_v1
  planner:
    horizon: 3
    decay: 0.9
    pool:
      target: 130
    mip_gap: 0.001
    time_limit_s: 600
    objective: mean
  policy:
    max_hits: 1
    hit_min_gain: 4.0
    chips:
      scheduler: season_v1
      arm: optimised
      force_play: true
    captain: max_xpts
    lineup_reopt: true
    price_forecast: mean_gw_delta
    bench_weight: 0.0
  env:
    mc_backend: native
"""

_SPEC_V1 = "name: dc_prod_v1\nkind: rolling_mean\nparams: {window: 3}\n"
_SPEC_V1_EDITED = "name: dc_prod_v1\nkind: rolling_mean\nparams: {window: 5}\n"
_SPEC_V2 = "name: dc_prod_v2\nkind: rolling_mean\nparams: {window: 5}\n"


def _prod_retarget(name: str) -> str:
    return _PROD.replace("dc_prod_v1", name)


def test_parse_production_models() -> None:
    assert parse_production_models(_PROD) == ["dc_prod_v1"]


def test_extract_promote_eval_runs() -> None:
    body = (
        "See board.\n\npromote-eval-run: pe-abc123\nAlso promote-eval-run: other_id\n"
    )
    assert extract_promote_eval_runs(body) == ["pe-abc123", "other_id"]
    mixed = "experiment-run: exp_1\npromote-eval-run: pe_legacy\n"
    assert extract_promote_eval_runs(mixed) == ["exp_1", "pe_legacy"]


def test_unchanged_config_passes() -> None:
    result = check_production_governance(
        changed_paths=["src/fplt/cli.py", "README.md"],
        base_production_yaml=_PROD,
        head_production_yaml=_PROD,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        pr_body="",
    )
    assert result.passed
    assert result.reasons == ()


def test_changed_production_without_eval_link_fails() -> None:
    head = _prod_retarget("dc_prod_v2")
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH, model_spec_relpath("dc_prod_v2")],
        base_production_yaml=_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={
            model_spec_relpath("dc_prod_v1"): _SPEC_V1,
            model_spec_relpath("dc_prod_v2"): _SPEC_V2,
        },
        pr_body="Flip production to v2.",
        verdict_for_run=lambda _run_id: "keep",
    )
    assert not result.passed
    assert any("without a promote-eval link" in reason for reason in result.reasons)


def test_additive_ops_key_without_slate_change_passes() -> None:
    """ops-09: min_prior_seasons alone does not require a promote-eval (#285)."""
    head = _PROD + "min_prior_seasons: 3\n"
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        pr_body="Add history-guard threshold.",
    )
    assert result.passed
    assert result.gated_paths == ()
    assert result.reasons == ()


def test_live_ops_key_without_slate_change_passes() -> None:
    """ops-09: additive ``live:`` does not require a promote-eval (#439)."""
    head = _PROD + "live: false\n"
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        pr_body="Add live gate flag (still false).",
    )
    assert result.passed
    assert result.gated_paths == ()
    assert result.reasons == ()


def test_live_slate_changed_edge_cases() -> None:
    from fplt.automation.governance import _live_slate_changed

    assert _live_slate_changed(None, None) is False
    assert _live_slate_changed(None, _PROD) is True
    assert _live_slate_changed(_PROD, None) is True
    assert _live_slate_changed("[]\n", _PROD) is True
    assert _live_slate_changed(_PROD, _PROD) is False


def test_shadow_predict_line_additions_do_not_gate_promote_eval() -> None:
    """#389: prediction-only lines do not retarget the live decision slate."""
    base_with_lines = (
        _PROD
        + "lines:\n"
        + "  - {line: primary, spec: dc_prod_v1, horizon: 3, role: primary}\n"
    )
    head = (
        base_with_lines
        + "  - {line: rm_h1, spec: rolling_mean_v1, horizon: 1, role: shadow_predict}\n"
    )
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=base_with_lines,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        pr_body="Add shadow_predict weekly lines.",
    )
    assert result.passed
    assert result.gated_paths == ()
    assert result.reasons == ()


def test_candidate_line_additions_do_not_gate_promote_eval() -> None:
    """#391: baseline/challenger candidate lines do not retarget primary."""
    base_with_lines = (
        _PROD
        + "lines:\n"
        + "  - {line: primary, spec: dc_prod_v1, horizon: 3, role: primary}\n"
        + "  - {line: v4_h5, spec: dc_prod_v1, horizon: 5, role: candidate}\n"
    )
    head = (
        base_with_lines
        + "  - {line: ep_next_h3, spec: ep_next_v1, horizon: 3, role: candidate, "
        + "squad_mode: virtual}\n"
    )
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=base_with_lines,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        pr_body="Add ep_next_h3 baseline virtual line (#391).",
    )
    assert result.passed
    assert result.gated_paths == ()
    assert result.reasons == ()


def test_primary_line_change_still_gates_when_candidates_also_present() -> None:
    """#389 / #391: changing the primary still requires promote-eval."""
    from fplt.automation.governance import _live_slate_changed

    base = (
        _PROD
        + "lines:\n"
        + "  - {line: primary, spec: dc_prod_v1, horizon: 3, role: primary}\n"
        + "  - {line: rm_h1, spec: rolling_mean_v1, horizon: 1, role: shadow_predict}\n"
    )
    head = (
        _PROD
        + "lines:\n"
        + "  - {line: primary, spec: dc_prod_v1, horizon: 5, role: primary}\n"
        + "  - {line: rm_h1, spec: rolling_mean_v1, horizon: 1, role: shadow_predict}\n"
    )
    assert _live_slate_changed(base, head) is True


def test_decision_lines_payload_keeps_non_mapping_entries() -> None:
    from fplt.automation.governance import _decision_lines_payload

    raw = [
        {"line": "p", "role": "primary"},
        "not-a-mapping",
        {"line": "c", "role": "candidate"},
        {"line": "s", "role": "shadow_predict"},
    ]
    assert _decision_lines_payload(raw) == [
        {"line": "p", "role": "primary"},
        "not-a-mapping",
    ]
    assert _decision_lines_payload("not-a-list") == "not-a-list"


def test_changed_production_with_passing_eval_link_passes() -> None:
    head = _prod_retarget("dc_prod_v2")
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH, model_spec_relpath("dc_prod_v2")],
        base_production_yaml=_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={
            model_spec_relpath("dc_prod_v1"): _SPEC_V1,
            model_spec_relpath("dc_prod_v2"): _SPEC_V2,
        },
        pr_body="promote-eval-run: pe-keep-1\n",
        verdict_for_run=lambda run_id: {"pe-keep-1": "keep"}.get(run_id),
    )
    assert result.passed
    assert result.promote_eval_runs == ("pe-keep-1",)


def test_changed_production_with_failing_verdict_fails() -> None:
    head = _prod_retarget("dc_prod_v2")
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        pr_body="promote-eval-run: pe-drop-1\n",
        verdict_for_run=lambda run_id: {"pe-drop-1": "drop"}.get(run_id),
    )
    assert not result.passed
    assert any("no passing (keep) verdict" in reason for reason in result.reasons)


def test_in_place_spec_edit_fails_even_with_link() -> None:
    rel = model_spec_relpath("dc_prod_v1")
    result = check_production_governance(
        changed_paths=[rel],
        base_production_yaml=_PROD,
        head_production_yaml=_PROD,
        base_model_specs={rel: _SPEC_V1},
        head_model_specs={rel: _SPEC_V1_EDITED},
        pr_body="promote-eval-run: pe-keep-1\n",
        verdict_for_run=lambda _run_id: "keep",
    )
    assert not result.passed
    assert result.in_place_edits == (rel,)
    assert any("in-place edit" in reason for reason in result.reasons)


def test_resolve_verdict_from_summary_json(tmp_path: Path) -> None:
    run_id = "pe-local-1"
    summary = tmp_path / "runs" / f"run={run_id}" / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text('{"verdict": "keep"}\n', encoding="utf-8")
    assert resolve_promote_eval_verdict(run_id, data_dir=tmp_path) == "keep"


def test_resolve_verdict_from_experiment_tree(tmp_path: Path) -> None:
    """Prefer ``experiments/exp=<id>/results/verdict.json`` (#463)."""
    run_id = "exp_keep_1"
    verdict = tmp_path / "experiments" / f"exp={run_id}" / "results" / "verdict.json"
    verdict.parent.mkdir(parents=True)
    verdict.write_text('{"verdict": "keep"}\n', encoding="utf-8")
    assert resolve_promote_eval_verdict(run_id, data_dir=tmp_path) == "keep"


def test_resolve_verdict_missing(tmp_path: Path) -> None:
    assert resolve_promote_eval_verdict("missing-run", data_dir=tmp_path) is None


def test_parse_production_models_rejects_empty() -> None:
    with pytest.raises(ValueError, match="models"):
        parse_production_models("plan_horizon: 3\n")


def test_parse_production_models_rejects_non_mapping() -> None:
    with pytest.raises(ValueError, match="mapping"):
        parse_production_models("- just a list\n")


def test_parse_production_models_rejects_blank_names() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        parse_production_models("models:\n  - ''\n")


def test_governance_result_failures_property() -> None:
    ok = GovernanceResult(passed=True, reasons=("ignored",))
    assert ok.failures == ()
    bad = GovernanceResult(passed=False, reasons=("boom",))
    assert bad.failures == ("boom",)


def test_default_verdict_lookup_used_when_gated(
    tmp_path: Path,
) -> None:
    run_id = "pe-from-data"
    summary = tmp_path / "runs" / f"run={run_id}" / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text('{"verdict": "KEEP"}\n', encoding="utf-8")
    head = _prod_retarget("dc_prod_v2")
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        pr_body=f"promote-eval-run: {run_id}\n",
        data_dir=tmp_path,
    )
    assert result.passed


def test_missing_verdict_details_fail() -> None:
    head = _prod_retarget("dc_prod_v2")
    result = check_production_governance(
        changed_paths=[PRODUCTION_RELPATH],
        base_production_yaml=_PROD,
        head_production_yaml=head,
        base_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        head_model_specs={model_spec_relpath("dc_prod_v1"): _SPEC_V1},
        pr_body="promote-eval-run: pe-gone\n",
        verdict_for_run=lambda _run_id: None,
    )
    assert not result.passed
    assert any("pe-gone=missing" in reason for reason in result.reasons)


def test_in_place_skips_when_base_spec_missing() -> None:
    rel = model_spec_relpath("dc_prod_v1")
    result = check_production_governance(
        changed_paths=[rel],
        base_production_yaml=_PROD,
        head_production_yaml=_PROD,
        base_model_specs={},
        head_model_specs={rel: _SPEC_V1_EDITED},
        pr_body="promote-eval-run: pe-keep-1\n",
        verdict_for_run=lambda _run_id: "keep",
    )
    # Gated (listed at head/base) but not in-place without a base text.
    assert result.gated_paths == (rel,)
    assert result.in_place_edits == ()
    assert result.passed


def test_deleted_listed_spec_counts_as_in_place() -> None:
    rel = model_spec_relpath("dc_prod_v1")
    result = check_production_governance(
        changed_paths=[rel],
        base_production_yaml=_PROD,
        head_production_yaml=_PROD,
        base_model_specs={rel: _SPEC_V1},
        head_model_specs={},
        pr_body="promote-eval-run: pe-keep-1\n",
        verdict_for_run=lambda _run_id: "keep",
    )
    assert not result.passed
    assert result.in_place_edits == (rel,)


def test_resolve_verdict_from_registry_yaml(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "\n".join(
            [
                "schema_version: 2",
                "entries:",
                "  - id: pe-reg-1",
                "    written:",
                "      date: '2026-01-01'",
                "      path: modelspec",
                "      verdict: keep",
                "  - id: idea-only",
                "    hypothesis: h",
                "    spec: s.yaml",
                "    status: keep",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert resolve_promote_eval_verdict("pe-reg-1", registry_path=registry) == "keep"
    assert resolve_promote_eval_verdict("other", registry_path=registry) is None
    # A runner status is not a written call: governance never reads it (B2c).
    assert resolve_promote_eval_verdict("idea-only", registry_path=registry) is None


def test_resolve_verdict_bad_registry_returns_none(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text("not: valid: registry\n", encoding="utf-8")
    assert resolve_promote_eval_verdict("x", registry_path=registry) is None


def test_resolve_verdict_from_promote_eval_tree(tmp_path: Path) -> None:
    run_id = "pe-nested"
    summary = tmp_path / "promote_eval" / "board" / run_id / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text('{"verdict": "keep"}\n', encoding="utf-8")
    assert resolve_promote_eval_verdict(run_id, data_dir=tmp_path) == "keep"


def test_resolve_verdict_ignores_invalid_summary(tmp_path: Path) -> None:
    run_id = "pe-bad-summary"
    summary = tmp_path / "runs" / f"run={run_id}" / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text("[1, 2, 3]\n", encoding="utf-8")
    assert resolve_promote_eval_verdict(run_id, data_dir=tmp_path) is None
    summary.write_text('{"verdict": ""}\n', encoding="utf-8")
    assert resolve_promote_eval_verdict(run_id, data_dir=tmp_path) is None
    summary.write_text("{not-json", encoding="utf-8")
    assert resolve_promote_eval_verdict(run_id, data_dir=tmp_path) is None


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=root,
        check=True,
        capture_output=True,
    )


def test_check_git_production_governance_on_temp_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    prod = repo / PRODUCTION_RELPATH
    prod.parent.mkdir(parents=True)
    prod.write_text(_PROD, encoding="utf-8")
    spec = repo / model_spec_relpath("dc_prod_v1")
    spec.parent.mkdir(parents=True)
    spec.write_text(_SPEC_V1, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "base"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    # Unrelated change → pass.
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "docs"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    ok = check_git_production_governance(
        repo=repo,
        base_ref=base,
        head_ref="HEAD",
        pr_body="",
    )
    assert ok.passed

    # Production retarget without promote-eval link → fail.
    prod.write_text(_prod_retarget("dc_prod_v2"), encoding="utf-8")
    (repo / model_spec_relpath("dc_prod_v2")).write_text(_SPEC_V2, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "prod"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    bad = check_git_production_governance(
        repo=repo,
        base_ref=base,
        head_ref="HEAD",
        pr_body="no link",
        verdict_for_run=lambda _rid: "keep",
    )
    assert not bad.passed
    assert any("without a promote-eval link" in r for r in bad.reasons)


def test_challenger_lines_payload_filters_to_challenger_dicts() -> None:
    from fplt.automation.governance import _challenger_lines_payload

    challenger = {"line": "challenger_h3", "spec": "x", "role": "candidate"}
    raw = [
        "not-a-dict",
        {"line": "v4_h5", "role": "candidate"},
        {"line": 7},
        challenger,
    ]
    assert _challenger_lines_payload(raw) == [challenger]
    # Non-list input is passed through for the caller's equality comparison.
    assert _challenger_lines_payload(None) is None


def test_live_slate_changed_when_challenger_slot_set() -> None:
    from fplt.automation.governance import _live_slate_changed

    base = "lines:\n  - {line: v4_h3, role: primary}\n"
    head = base + "  - {line: challenger_h3, spec: s, role: candidate}\n"
    assert _live_slate_changed(base, head) is True
    other = base + "  - {line: v4_h5, role: candidate}\n"
    assert _live_slate_changed(base, other) is False


def test_verdict_from_summary_reads_experiment_overall(tmp_path: Path) -> None:
    from fplt.automation.governance import _verdict_from_summary

    path = tmp_path / "verdict.json"
    path.write_text('{"overall": " KEEP "}', encoding="utf-8")
    assert _verdict_from_summary(path) == "keep"
    path.write_text('{"overall": "  "}', encoding="utf-8")
    assert _verdict_from_summary(path) is None


_OLD_HASH = "a" * 64
_NEW_HASH = "b" * 64


def _aliases(*rows: tuple[str, str, str]) -> str:
    body = "".join(
        f"  - name: {name}\n    old_model_id: x\n    old_spec_hash: {old}\n"
        f"    new_model_id: y\n    new_spec_hash: {new}\n"
        for name, old, new in rows
    )
    return f"schema_version: 1\naliases:\n{body}" if rows else "aliases: []\n"


def _lock(**hashes: str) -> str:
    return "schema_version: 1\nhashes:\n" + "".join(
        f"  {name}: {digest}\n" for name, digest in hashes.items()
    )


def _identity_move(**overrides: str | None) -> IdentityFiles:
    files: dict[str, str | None] = {
        "base_aliases": _aliases(),
        "head_aliases": _aliases(("dc_prod_v1", _OLD_HASH, _NEW_HASH)),
        "base_lock": _lock(dc_prod_v1=_OLD_HASH),
        "head_lock": _lock(dc_prod_v1=_NEW_HASH),
    }
    files.update(overrides)
    return IdentityFiles(**files)


def _edit(identity: IdentityFiles | None, *, pr_body: str = "") -> GovernanceResult:
    rel = model_spec_relpath("dc_prod_v1")
    return check_production_governance(
        changed_paths=[rel, ALIASES_RELPATH, LOCK_RELPATH],
        base_production_yaml=_PROD,
        head_production_yaml=_PROD,
        base_model_specs={rel: _SPEC_V1},
        head_model_specs={rel: _SPEC_V1_EDITED},
        pr_body=pr_body,
        identity=identity,
    )


def test_audited_identity_move_passes_without_link() -> None:
    """F1: a new alias row plus the matching lock move is not an in-place edit."""
    result = _edit(_identity_move())
    rel = model_spec_relpath("dc_prod_v1")
    assert result.passed, result.reasons
    assert result.identity_moves == (rel,)
    assert result.in_place_edits == ()
    assert result.gated_paths == ()


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("no identity files", None),
        (
            "row already at base",
            {"base_aliases": _aliases(("dc_prod_v1", _OLD_HASH, _NEW_HASH))},
        ),
        ("lock not moved", {"head_lock": _lock(dc_prod_v1=_OLD_HASH)}),
        ("lock moved elsewhere", {"head_lock": _lock(dc_prod_v1="c" * 64)}),
        ("base lock differs", {"base_lock": _lock(dc_prod_v1="c" * 64)}),
        (
            "row for another spec",
            {"head_aliases": _aliases(("other_v1", _OLD_HASH, _NEW_HASH))},
        ),
        (
            "row with no move",
            {"head_aliases": _aliases(("dc_prod_v1", _OLD_HASH, _OLD_HASH))},
        ),
        ("garbled alias file", {"head_aliases": "- not a mapping\n"}),
        ("non-mapping alias row", {"head_aliases": "aliases: [dc_prod_v1]\n"}),
        ("garbled lock", {"head_lock": "hashes: [1, 2]\n"}),
    ],
)
def test_edit_without_audited_move_still_fails(
    label: str, overrides: dict[str, str] | None
) -> None:
    identity = None if overrides is None else _identity_move(**overrides)
    result = _edit(identity, pr_body="promote-eval-run: pe-keep-1\n")
    assert not result.passed, label
    assert result.in_place_edits == (model_spec_relpath("dc_prod_v1"),), label
    assert result.identity_moves == (), label


def test_audited_move_of_deleted_spec_still_fails() -> None:
    rel = model_spec_relpath("dc_prod_v1")
    result = check_production_governance(
        changed_paths=[rel],
        base_production_yaml=_PROD,
        head_production_yaml=_PROD,
        base_model_specs={rel: _SPEC_V1},
        head_model_specs={},
        pr_body="",
        identity=_identity_move(),
    )
    assert not result.passed
    assert result.in_place_edits == (rel,)


def test_audited_move_does_not_excuse_a_slate_retarget() -> None:
    rel = model_spec_relpath("dc_prod_v1")
    result = check_production_governance(
        changed_paths=[rel, PRODUCTION_RELPATH],
        base_production_yaml=_PROD,
        head_production_yaml=_PROD.replace("plan_horizon: 3", "plan_horizon: 4"),
        base_model_specs={rel: _SPEC_V1},
        head_model_specs={rel: _SPEC_V1_EDITED},
        pr_body="",
        identity=_identity_move(),
    )
    assert not result.passed
    assert result.gated_paths == (PRODUCTION_RELPATH,)


def test_git_governance_reads_alias_and_lock(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    files = {
        PRODUCTION_RELPATH: _PROD,
        model_spec_relpath("dc_prod_v1"): _SPEC_V1,
        ALIASES_RELPATH: _aliases(),
        LOCK_RELPATH: _lock(dc_prod_v1=_OLD_HASH),
    }

    def commit(message: str) -> str:
        for rel, text in files.items():
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", message], cwd=repo, check=True)
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    base = commit("base")
    files[model_spec_relpath("dc_prod_v1")] = _SPEC_V1_EDITED
    files[ALIASES_RELPATH] = _aliases(("dc_prod_v1", _OLD_HASH, _NEW_HASH))
    files[LOCK_RELPATH] = _lock(dc_prod_v1=_NEW_HASH)
    commit("move")
    result = check_git_production_governance(repo=repo, base_ref=base)
    assert result.passed, result.reasons
    assert result.identity_moves == (model_spec_relpath("dc_prod_v1"),)

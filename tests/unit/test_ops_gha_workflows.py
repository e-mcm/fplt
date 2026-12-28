"""ops-tick / ops-catchup / release GHA workflows: schedule, prod, gates."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]
_WORKFLOWS = _REPO / ".github" / "workflows"
_ACTIONS = _REPO / ".github" / "actions"


def _load(name: str) -> dict:
    return yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))


def _on(doc: dict) -> dict:
    value = doc.get("on", doc.get(True))
    assert isinstance(value, dict), "workflow missing on:"
    return value


def test_ops_tick_workflow_has_offset_schedule_and_dispatch() -> None:
    doc = _load("ops-tick.yml")
    on = _on(doc)
    crons = [entry["cron"] for entry in on["schedule"]]
    assert "7,22,37,52 * * * *" in crons
    assert "workflow_dispatch" in on
    assert on["workflow_dispatch"]["inputs"]["simulate_failure"]["type"] == "boolean"
    run_now = on["workflow_dispatch"]["inputs"]["run_now"]
    assert run_now["type"] == "boolean"
    assert run_now["default"] is False


def test_ops_tick_workflow_passes_run_now_to_cli() -> None:
    """``run_now`` dispatch input is forwarded as ``fplt ops-tick --run-now`` (#364)."""
    text = (_WORKFLOWS / "ops-tick.yml").read_text(encoding="utf-8")
    assert "inputs.run_now" in text
    assert "--run-now" in text
    tick_steps = _load("ops-tick.yml")["jobs"]["tick"]["steps"]
    run_step = next(s for s in tick_steps if s.get("name") == "Run ops-tick")
    assert "fplt ops-tick" in run_step["run"]
    assert "--run-now" in run_step["run"]


def test_ops_catchup_workflow_is_dispatch_only() -> None:
    doc = _load("ops-catchup.yml")
    on = _on(doc)
    assert "workflow_dispatch" in on
    assert "schedule" not in on


def test_ops_workflows_share_concurrency_group() -> None:
    for name in ("ops-tick.yml", "ops-catchup.yml"):
        doc = _load(name)
        assert doc["concurrency"]["group"] == "ops"
        assert doc["concurrency"]["cancel-in-progress"] is False


def test_ops_workflows_have_timeouts() -> None:
    tick = _load("ops-tick.yml")
    assert tick["jobs"]["tick"]["timeout-minutes"] == 90
    assert tick["jobs"]["alerts"]["timeout-minutes"] == 5
    catchup = _load("ops-catchup.yml")
    assert catchup["jobs"]["catchup"]["timeout-minutes"] == 180
    assert catchup["jobs"]["alerts"]["timeout-minutes"] == 5


def test_ops_workflows_gate_on_live_config_before_deps() -> None:
    """#439: live/OPS_PAUSE gate uses stdlib script before uv sync; no OPS_LIVE."""
    for name, job, run_name in (
        ("ops-tick.yml", "tick", "Run ops-tick"),
        ("ops-catchup.yml", "catchup", "Run ops-catchup"),
    ):
        text = (_WORKFLOWS / name).read_text(encoding="utf-8")
        assert "vars.OPS_LIVE" not in text, name
        assert "OPS_LIVE" not in text, name
        assert "vars.OPS_PAUSE" in text, name
        assert "scripts/ops_live_gate.py" in text, name
        assert "force_live" in text, name

        steps = _load(name)["jobs"][job]["steps"]
        names = [s.get("name") for s in steps]
        assert "Gate on live config" in names, name
        assert "Install Python deps" in names, name
        assert names.index("Gate on live config") < names.index(
            "Install Python deps"
        ), name
        gate = next(s for s in steps if s.get("name") == "Gate on live config")
        assert "scripts/ops_live_gate.py" in gate["run"]
        assert gate.get("env", {}).get("OPS_PAUSE") == "${{ vars.OPS_PAUSE }}"
        run_step = next(s for s in steps if s.get("name") == run_name)
        assert f"fplt {run_name.removeprefix('Run ')}" in run_step["run"]


def test_ops_tick_checks_secrets_before_run() -> None:
    """ops-tick preflight fails empty secrets before Run ops-tick (#362)."""
    steps = _load("ops-tick.yml")["jobs"]["tick"]["steps"]
    names = [s.get("name") for s in steps]
    assert "Check required secrets are non-empty" in names
    assert "Run ops-tick" in names
    assert names.index("Check required secrets are non-empty") < names.index(
        "Run ops-tick"
    )
    check = next(
        s for s in steps if s.get("name") == "Check required secrets are non-empty"
    )
    assert check.get("uses") == "./.github/actions/check-nonempty-env"
    assert "FPLT_ENTRY_ID" in check["with"]["names"]
    action = (_ACTIONS / "check-nonempty-env" / "action.yml").read_text(
        encoding="utf-8"
    )
    assert "::error::" in action
    assert "never echo" in action.lower() or "Never echoes" in action


def test_ops_preflight_does_not_require_fpl_token() -> None:
    """The FPL token is optional for ops planning (#363); preflight only warns.

    Regression: #362's preflight listed ``FPLT_FPL_API_TOKEN`` as required, so
    ops-tick failed before planning even though public squad state needs no
    token.
    """
    for name, job in (("ops-tick.yml", "tick"), ("ops-catchup.yml", "catchup")):
        steps = _load(name)["jobs"][job]["steps"]
        check = next(
            s for s in steps if s.get("name") == "Check required secrets are non-empty"
        )
        required = check["with"]["names"].split()
        assert "FPLT_ENTRY_ID" in required, name
        assert "FPLT_FPL_API_TOKEN" not in required, name
        warn = next(
            s for s in steps if s.get("name") == "Warn if FPL API token is unset"
        )
        assert "::warning::" in warn["run"], name
        assert "::error::" not in warn["run"], name
        names = [s.get("name") for s in steps]
        run_name = "Run ops-tick" if job == "tick" else "Run ops-catchup"
        assert names.index("Warn if FPL API token is unset") < names.index(run_name)


def test_r2_environment_jobs_check_nonempty_secrets() -> None:
    """Every environment:r2 job that reads R2 secrets has the preflight (#362)."""
    for path in sorted(_WORKFLOWS.glob("*.yml")):
        doc = _load(path.name)
        for job_id, body in doc["jobs"].items():
            if body.get("environment") != "r2":
                continue
            dumped = yaml.safe_dump(body)
            if "secrets.R2_" not in dumped:
                continue
            steps = body.get("steps") or []
            assert any(
                isinstance(s, dict)
                and s.get("uses") == "./.github/actions/check-nonempty-env"
                for s in steps
            ), f"{path.name}::{job_id}"


def test_ops_workflows_export_job_started_at() -> None:
    for name, job in (("ops-tick.yml", "tick"), ("ops-catchup.yml", "catchup")):
        steps = _load(name)["jobs"][job]["steps"]
        record = steps[0]
        assert record.get("name") == "Record job start"
        assert "JOB_STARTED_AT=" in record["run"]
        run_step = next(
            s for s in steps if str(s.get("name", "")).startswith("Run ops-")
        )
        assert (
            run_step.get("env", {}).get("JOB_STARTED_AT") == "${{ env.JOB_STARTED_AT }}"
        )


def test_ops_workflows_checkout_prod_with_bootstrap() -> None:
    for name, job in (("ops-tick.yml", "tick"), ("ops-catchup.yml", "catchup")):
        steps = _load(name)["jobs"][job]["steps"]
        assert any(s.get("uses") == "./.github/actions/checkout-prod" for s in steps), (
            name
        )
    action = (_ACTIONS / "checkout-prod" / "action.yml").read_text(encoding="utf-8")
    assert "refs/tags/prod" in action
    assert "bootstrapping" in action
    assert "FPLT_PROD_TAG=prod" in action


def test_ops_workflows_ping_heartbeat_and_notify_failure() -> None:
    for name, job in (("ops-tick.yml", "tick"), ("ops-catchup.yml", "catchup")):
        doc = _load(name)
        alerts = doc["jobs"]["alerts"]
        assert alerts["needs"] == job
        assert alerts["if"] == "always()"
        steps = alerts["steps"]
        heartbeats = [
            s for s in steps if s.get("uses") == "./.github/actions/heartbeat"
        ]
        failures = [
            s for s in steps if s.get("uses") == "./.github/actions/notify-failure"
        ]
        assert len(heartbeats) == 1, name
        assert len(failures) == 1, name
        assert failures[0]["with"]["ntfy_url"] == "${{ secrets.NTFY_URL }}"


def test_ops_tick_heartbeat_secret_is_ops_tick() -> None:
    steps = _load("ops-tick.yml")["jobs"]["alerts"]["steps"]
    heartbeat = next(s for s in steps if s.get("uses") == "./.github/actions/heartbeat")
    assert heartbeat["with"]["ping_url"] == "${{ secrets.HC_PING_URL_OPS_TICK }}"


def test_ops_catchup_heartbeat_secret_is_ops_catchup() -> None:
    steps = _load("ops-catchup.yml")["jobs"]["alerts"]["steps"]
    heartbeat = next(s for s in steps if s.get("uses") == "./.github/actions/heartbeat")
    assert heartbeat["with"]["ping_url"] == "${{ secrets.HC_PING_URL_OPS_CATCHUP }}"


def test_release_workflow_refuses_on_red_ci_freeze_or_smoke() -> None:
    doc = _load("release.yml")
    on = _on(doc)
    assert "workflow_dispatch" in on
    assert "ref" in on["workflow_dispatch"]["inputs"]
    text = (_WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert "refusing release: CI is red" in text
    assert "fplt release" in text
    assert "ci-status" in text
    job = doc["jobs"]["release"]
    assert job["timeout-minutes"] == 30
    step_names = [s.get("name") for s in job["steps"]]
    assert "Require CI green on candidate" in step_names
    assert "Run freeze + smoke gates" in step_names


def test_capture_workflows_r2_only_no_branch_publish() -> None:
    """Capture jobs upload via push-raw only; no snapshots-branch publish (#461)."""
    for name in (
        "snapshot.yml",
        "understat.yml",
        "football_data.yml",
        "vaastav.yml",
        "touchline.yml",
    ):
        text = (_WORKFLOWS / name).read_text(encoding="utf-8")
        assert "push-raw" in text, name
        assert "Publish to the snapshots branch" not in text, name
        assert "git worktree" not in text, name
        assert "HEAD:snapshots" not in text, name


def test_vaastav_workflow_keeps_cache_outside_raw() -> None:
    """vaastav.yml passes --cache-dir under RUNNER_TEMP, not under raw/ (#339)."""
    text = (_WORKFLOWS / "vaastav.yml").read_text(encoding="utf-8")
    assert '--cache-dir "$RUNNER_TEMP/vaastav_cache"' in text
    assert '--status-dir "$RUNNER_TEMP/status"' in text
    assert '--out "$RUNNER_TEMP/raw"' in text


def test_vaastav_capture_timeout_is_90() -> None:
    """Full vaastav mirror needs headroom beyond the default 30 (#353)."""
    doc = _load("vaastav.yml")
    assert doc["jobs"]["capture"]["timeout-minutes"] == 90


def test_capture_status_pushed_only_after_successful_upload() -> None:
    """Status push runs after Upload and only when uploaded=true (#353)."""
    for name in (
        "vaastav.yml",
        "understat.yml",
        "football_data.yml",
    ):
        doc = _load(name)
        steps = doc["jobs"]["capture"]["steps"]
        names = [s.get("name") for s in steps]
        assert "Upload to R2" in names, name
        assert "Push capture status" in names, name
        assert names.index("Upload to R2") < names.index("Push capture status"), name
        status = next(s for s in steps if s.get("name") == "Push capture status")
        assert status.get("if") == "steps.upload.outputs.uploaded == 'true'", name


def test_football_data_dispatch_backfills_a_season_under_todays_stamp() -> None:
    """Past-season E0 backfill goes through the script, never a historical stamp."""
    doc = _load("football_data.yml")
    inputs = _on(doc)["workflow_dispatch"]["inputs"]
    assert inputs["season"]["type"] == "string"
    assert inputs["season"]["default"] == ""
    step = next(s for s in doc["jobs"]["capture"]["steps"] if s.get("id") == "capture")
    assert step["env"]["SEASON_INPUT"] == "${{ inputs.season }}"
    run = step["run"]
    assert 'CAPTURED_AT="$(date -u +%Y-%m-%d)"' in run
    assert '--season "$SEASON_INPUT"' in run
    assert "${{" not in run  # inputs reach the shell via env only


def test_football_data_fixtures_capture_is_throttled_and_alerts_when_stale() -> None:
    """Regression (bug:workflow): a sparse 3-hourly cron left GW13 without odds.

    The 15-minute cron passes the R2 listing to the script's throttle (due every
    3 h plus at T-24h / T-6h / T-90m), and a stale run sends an ntfy.
    """
    doc = _load("football_data.yml")
    crons = [entry["cron"] for entry in _on(doc)["schedule"]]
    assert crons == ["0 6 1 * *", "12,27,42,57 * * * *"]
    steps = doc["jobs"]["capture"]["steps"]
    names = [s.get("name") for s in steps]
    listing = names.index("List existing fixtures.csv captures")
    assert listing < names.index("Capture football-data CSVs")
    list_run = steps[listing]["run"]
    assert 'rm -f "$known"' in list_run  # failed listing → unknown, not empty
    capture = next(s for s in steps if s.get("id") == "capture")["run"]
    assert '[ "$SCHEDULE" = "12,27,42,57 * * * *" ]' in capture
    assert "--only-if-due" in capture
    assert '--known "$RUNNER_TEMP/known_football_data.txt"' in capture
    outputs = doc["jobs"]["capture"]["outputs"]
    assert outputs["fixtures_stale"] == "${{ steps.capture.outputs.fixtures_stale }}"
    alerts = doc["jobs"]["alerts"]["steps"]
    stale = next(s for s in alerts if s.get("name") == "Notify stale fixtures.csv")
    assert stale["if"] == "needs.capture.outputs.fixtures_stale == 'true'"
    assert "${{" not in stale["run"]  # outputs reach the shell via env only
    assert "#fixtures-capture-stale" in stale["run"]


def test_touchline_capture_enables_the_flag_and_pushes_raw_only() -> None:
    """touchline.yml fetches with the flag on and uploads only raw/ (no staging)."""
    doc = _load("touchline.yml")
    steps = doc["jobs"]["capture"]["steps"]
    capture = next(s for s in steps if s.get("id") == "capture")
    assert capture["env"]["FPLT_TOUCHLINE_LINEUPS_ENABLED"] == "1"
    assert capture["env"]["FPLT_DATA_DIR"] == "${{ runner.temp }}/data"
    assert "fplt ingest-lineups --fetch" in capture["run"]
    assert 'echo "source_ok=true" >> "$GITHUB_OUTPUT"' in capture["run"]
    upload = next(s for s in steps if s.get("id") == "upload")
    assert upload["with"]["src"] == "${{ runner.temp }}/data/raw"
    assert upload["if"] == "always()"


def test_touchline_workflow_also_captures_premprojections_raw() -> None:
    """The Prem Projections page is captured raw-only, before the R2 upload."""
    steps = _load("touchline.yml")["jobs"]["capture"]["steps"]
    names = [s.get("name") for s in steps]
    wanted = "Capture Prem Projections start probabilities"
    capture = next(s for s in steps if s.get("name") == wanted)
    assert capture["env"]["FPLT_PREMPROJECTIONS_LINEUPS_ENABLED"] == "1"
    assert capture["env"]["FPLT_DATA_DIR"] == "${{ runner.temp }}/data"
    assert "fplt capture-premprojections" in capture["run"]
    assert names.index(capture["name"]) < names.index("Upload to R2")


def _release_ci_step_script() -> str:
    steps = _load("release.yml")["jobs"]["release"]["steps"]
    step = next(s for s in steps if s.get("name") == "Require CI green on candidate")
    return step["run"]


def _run_release_ci_step(
    tmp_path: Path, *, statuses: list[dict], ci_conclusion: str | None
) -> tuple[int, str]:
    """Run the release CI-gate script with a stub ``gh`` that evaluates ``--jq``."""

    status_doc = {
        "state": "pending" if not statuses else statuses[0]["state"],
        "total_count": len(statuses),
        "statuses": statuses,
    }
    runs = (
        [] if ci_conclusion is None else [{"name": "CI", "conclusion": ci_conclusion}]
    )
    (tmp_path / "status.json").write_text(json.dumps(status_doc))
    (tmp_path / "runs.json").write_text(json.dumps({"workflow_runs": runs}))
    stub = tmp_path / "gh"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "url = args[1]\n"
        "jq = args[args.index('--jq') + 1]\n"
        "name = 'status.json' if '/status' in url else 'runs.json'\n"
        f"doc = open({str(tmp_path)!r} + '/' + name).read()\n"
        "out = subprocess.run(\n"
        "    ['jq', '-r', jq], input=doc, capture_output=True, text=True, check=True\n"
        ")\n"
        "sys.stdout.write(out.stdout)\n"
    )
    stub.chmod(0o755)
    output = tmp_path / "out"
    bash = shutil.which("bash")
    assert bash is not None
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "CANDIDATE_SHA": "abc123",
        "REPOSITORY": "o/r",
        "GITHUB_OUTPUT": str(output),
    }
    proc = subprocess.run(  # noqa: S603 - fixed bash, local stub only
        [bash, "-c", _release_ci_step_script()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, output.read_text() if output.exists() else ""


def test_release_ci_gate_passes_with_no_legacy_statuses_and_green_ci(
    tmp_path: Path,
) -> None:
    """Regression: zero commit statuses read as pending and blocked every release."""
    code, out = _run_release_ci_step(tmp_path, statuses=[], ci_conclusion="success")
    assert code == 0
    assert "ci_status=success" in out


def test_release_ci_gate_refuses_red_or_missing_ci(tmp_path: Path) -> None:
    code, out = _run_release_ci_step(tmp_path, statuses=[], ci_conclusion="failure")
    assert code == 1
    assert "ci_status=failure" in out
    code, out = _run_release_ci_step(tmp_path, statuses=[], ci_conclusion=None)
    assert code == 1
    assert "ci_status=unknown" in out


def test_release_ci_gate_respects_real_pending_status(tmp_path: Path) -> None:
    pending = [{"context": "ext", "state": "pending"}]
    code, out = _run_release_ci_step(
        tmp_path, statuses=pending, ci_conclusion="success"
    )
    assert code == 1
    assert "ci_status=pending" in out

"""Lint: library modules under ``src/fplt`` must not call ``print(`` (#310)."""

from __future__ import annotations

from pathlib import Path

from tests.source_scan import FpltSourceScan

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "fplt"

# Operator-facing surfaces may print; everything else must use logging.
_ALLOWED_RELATIVE = frozenset(
    {
        "cli.py",
        "cli_exp_run.py",
        "cli_spec.py",  # thin CLI surface for ``fplt spec mint`` (B3c)
        "cli_exp_cache.py",  # thin CLI surface for ``fplt exp cache`` (B6b)
        "cli_exp_pull.py",  # thin CLI for ``fplt exp pull-control-runs``
        "loop/auto_run_cli.py",  # thin CLI surface for ``fplt loop auto-run`` (B4)
        "loop/run_command_cli.py",  # thin CLI for ``fplt loop run-command`` (#448)
        "loop/proposer_cli.py",  # thin CLI surface for ``fplt loop proposer`` (B4)
        "loop/ideas_cli.py",  # thin CLI surface for ``fplt loop ideas`` (#443)
        "loop/exp_publish_cli.py",  # thin CLI surface for ``fplt exp publish`` (#447)
        "loop/exp_validate_cli.py",  # thin CLI surface for ``fplt exp validate`` (#444)
        "loop/exp_report_cli.py",  # thin CLI surface for ``fplt exp summary`` (#582)
        "automation/ci_report.py",  # CLI entry: GHA ::error:: lines (#557)
    }
)
_ALLOWED_PREFIXES = ("ui/",)


def _is_allowed(relative: str) -> bool:
    if relative in _ALLOWED_RELATIVE:
        return True
    return any(relative.startswith(prefix) for prefix in _ALLOWED_PREFIXES)


def test_no_print_outside_allowed_modules(fplt_source_scan: FpltSourceScan) -> None:
    """Fail when ``print(`` appears outside CLI / UI modules."""
    by_file: dict[str, list[int]] = {}
    for relative, lineno in fplt_source_scan.print_calls:
        by_file.setdefault(relative, []).append(lineno)
    offenders: list[str] = []
    for relative in sorted(by_file):
        if _is_allowed(relative):
            continue
        joined = ", ".join(str(n) for n in by_file[relative])
        offenders.append(f"{relative}: print( at line(s) {joined}")
    assert not offenders, "library print( calls:\n" + "\n".join(offenders)


def test_allowed_modules_still_exist() -> None:
    """Guard the allowlist paths so renames update the lint."""
    assert (_SRC_ROOT / "cli.py").is_file()
    assert (_SRC_ROOT / "cli_exp_run.py").is_file()
    assert (_SRC_ROOT / "loop" / "ideas_cli.py").is_file()
    assert (_SRC_ROOT / "loop" / "exp_validate_cli.py").is_file()
    assert (_SRC_ROOT / "ui").is_dir()

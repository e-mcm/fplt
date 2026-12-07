"""Kind guard: a capture into an empty runner dir must be told what R2 holds.

GHA capture jobs write into an empty ``$RUNNER_TEMP/raw`` and upload it. A
script that dedupes or throttles against earlier captures on disk sees none
there, so every run repeats a full capture (#609 for snapshots; vaastav wrote
a full mirror each week and never saw "upstream unchanged"). Every such step
must pass the script a ``--known*`` flag fed from R2, or be listed below.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
# ``scripts/<name>.py`` then ``--out "$RUNNER_TEMP/raw"``, across ``\`` lines.
_CAPTURE = re.compile(
    r"scripts/(\w+)\.py\b[^\n]*(?:\\\n[^\n]*)*?--out\s+\"\$RUNNER_TEMP/raw\""
)
_KNOWN = re.compile(r"--known[\w-]*")

# Capture scripts that still dedupe against an empty runner dir. THIS MUST ONLY
# SHRINK: give the script a --known* input from R2 and drop its entry.
_NO_KNOWN_STATE_YET = {
    "fetch_api_football": "min-interval throttle reads earlier captures on disk",
    "fetch_football_data": "same-day E0 path exists check reads the disk",
    "fetch_understat": "match_id write-once check reads the disk",
}


def _capture_steps() -> list[tuple[str, str, str]]:
    """``(workflow, script, run text)`` for each capture into ``$RUNNER_TEMP/raw``."""
    found: list[tuple[str, str, str]] = []
    for path in sorted((_ROOT / ".github" / "workflows").glob("*.yml")):
        doc: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job in (doc.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                run = str(step.get("run") or "")
                for match in _CAPTURE.finditer(run):
                    found.append((path.name, match.group(1), run))
    return found


def test_capture_steps_pass_known_state() -> None:
    steps = _capture_steps()
    assert {script for _, script, _ in steps} >= {"snapshot", "bootstrap_vaastav"}
    missing = sorted(
        f"{workflow}: {script}"
        for workflow, script, run in steps
        if not _KNOWN.search(run) and script not in _NO_KNOWN_STATE_YET
    )
    assert missing == [], (
        "capture writes into an empty $RUNNER_TEMP/raw without telling the script "
        f"what R2 holds; pass a --known* flag: {missing}"
    )


def test_allowlist_only_names_unfixed_capture_steps() -> None:
    unfixed = {script for _, script, run in _capture_steps() if not _KNOWN.search(run)}
    assert set(_NO_KNOWN_STATE_YET) == unfixed

"""Text-level reads of the ModelSpec files under ``configs/models``."""

from __future__ import annotations

from pathlib import Path

# First line ``fplt.models.spec_patch.render_minted_spec`` writes.
_MINT_HEADER = "# Minted from patched arm "


def hand_written_specs_with(text: str, models_dir: Path) -> set[str]:
    """Return the names of hand-written spec files that contain ``text``.

    Files written by ``fplt spec mint`` are left out. A ``keep`` verdict mints
    a new name that may set any flag its arm set, and ``registry.lock.yaml``
    pins it, so it is never an edit of a released spec.
    """
    return {
        path.name
        for path in models_dir.glob("*.yaml")
        if text in (body := path.read_text(encoding="utf-8"))
        and not body.startswith(_MINT_HEADER)
    }

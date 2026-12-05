"""Unit-test fixtures shared across ``tests/unit``."""

from __future__ import annotations

from typing import Any

import pytest

from fplt.backtest.inert import InertCheck


@pytest.fixture(autouse=True)
def _inert_precheck_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the inert pre-check a cheap "not inert" stub in unit tests.

    The real pre-check fits every arm on a few GWs. On the one-GW builder league
    most layered arms predict identically (the levers' inputs are absent), so
    promote-eval / ``fplt exp run`` tests would stop ``inert`` before the code
    they target. ``tests/unit/test_inert*.py`` override this fixture (same name)
    to exercise the real pre-check.
    """

    def _not_inert(*_args: Any, **kwargs: Any) -> InertCheck:
        return InertCheck(
            inert=False,
            source="precheck",
            reason="pre-check stubbed in unit tests",
            gws=tuple(kwargs.get("gws", ())),
        )

    # promote-eval A/B execute (and its inert pre-check) is retired (#463);
    # only ``exp_run`` still imports ``run_inert_precheck``.
    monkeypatch.setattr("fplt.backtest.exp_run.run_inert_precheck", _not_inert)

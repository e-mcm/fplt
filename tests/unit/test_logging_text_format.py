"""Operator text log format and redaction in text and JSON modes (#558)."""

from __future__ import annotations

import json
import logging
import re
import sys

import pytest

from fplt.utils.logging import (
    IsoUtcFormatter,
    configure_logging,
    log_context,
    reset_logging_for_tests,
    short_logger_name,
)

_LINE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ (INFO|WARNING|ERROR) ")


@pytest.fixture(autouse=True)
def _reset_logging() -> None:
    reset_logging_for_tests()
    yield
    reset_logging_for_tests()


def _record(**kw: object) -> logging.LogRecord:
    base: dict[str, object] = {
        "name": "fplt.automation.ops_tick",
        "level": logging.INFO,
        "pathname": __file__,
        "lineno": 1,
        "msg": "hello %s",
        "args": ("world",),
        "exc_info": None,
    }
    base.update(kw)
    return logging.LogRecord(**base)  # type: ignore[arg-type]


def test_short_logger_name_drops_prefix_and_keeps_two_parts() -> None:
    assert short_logger_name("fplt.automation.ops_tick") == "automation.ops_tick"
    assert short_logger_name("fplt.cli") == "cli"
    assert short_logger_name("a.b.c.d") == "c.d"


def test_text_line_is_single_line_with_trailing_context() -> None:
    rec = _record()
    rec.run_id = "r1"
    rec.checkpoint = "T-90m"
    rec.gw = 13
    rec.line = "ignored"
    out = IsoUtcFormatter().format(rec)
    assert "\n" not in out
    assert _LINE.match(out)
    assert "automation.ops_tick: hello world" in out
    assert out.endswith("run_id=r1 checkpoint=T-90m gw=13")
    assert "line=" not in out


def test_text_line_without_context_has_no_trailing_gap() -> None:
    assert IsoUtcFormatter().format(_record()).endswith("hello world")


def test_text_traceback_is_real_multiline() -> None:
    try:
        raise ValueError("kaboom")
    except ValueError:
        rec = _record(exc_info=sys.exc_info())
    out = IsoUtcFormatter().format(rec)
    lines = out.splitlines()
    assert lines[0].endswith("hello world")
    assert lines[1] == "Traceback (most recent call last):"
    assert lines[-1] == "ValueError: kaboom"
    assert "\\n" not in out


def test_text_formatter_includes_stack_info_and_never_raises() -> None:
    rec = _record(msg="bad %d", args=("x",))
    assert "unformattable" in IsoUtcFormatter().format(rec)
    rec2 = _record()
    rec2.stack_info = "Stack (most recent call last):\n  frame"
    assert IsoUtcFormatter().format(rec2).endswith("  frame")


def test_text_mode_redacts_message_and_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(secrets=("s3cr3t-token",), log_format="text")
    log = logging.getLogger("fplt.test.redact")
    with log_context(run_id="r9"):
        try:
            raise RuntimeError("failed with s3cr3t-token")
        except RuntimeError:
            log.exception("auth s3cr3t-token bad")
    err = capsys.readouterr().err
    assert "s3cr3t-token" not in err
    assert "auth *** bad" in err
    assert "RuntimeError: failed with ***" in err
    assert "run_id=r9" in err


def test_json_mode_redacts_message_and_exception(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(secrets=("s3cr3t-token",), log_format="json")
    log = logging.getLogger("fplt.test.redact")
    try:
        raise RuntimeError("failed with s3cr3t-token")
    except RuntimeError:
        log.exception("auth s3cr3t-token bad")
    err = capsys.readouterr().err
    assert "s3cr3t-token" not in err
    payload = json.loads(err.strip().splitlines()[-1])
    assert payload["message"] == "auth *** bad"
    assert "RuntimeError: failed with ***" in payload["exception"]


def test_reset_removes_cli_package_handler(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Regression: a leaked ``fplt`` CLI handler broke redaction tests.

    ``_configure_cli_logging`` binds a handler to the stderr of whichever test
    ran first; once that stream is closed every ``fplt.*`` log dumped an
    unredacted ``--- Logging error ---`` into later tests, order-dependently.
    """
    import io

    from fplt.cli import _configure_cli_logging

    _configure_cli_logging()
    package = logging.getLogger("fplt")
    cli_handlers = [h for h in package.handlers if getattr(h, "_fplt_cli", False)]
    assert cli_handlers
    cli_handlers[0].stream = io.StringIO()  # type: ignore[attr-defined]
    cli_handlers[0].stream.close()  # type: ignore[attr-defined]
    reset_logging_for_tests()
    assert not [h for h in package.handlers if getattr(h, "_fplt_cli", False)]
    logging.getLogger("fplt.test.redact").error("secret s3cr3t-token")
    assert "Logging error" not in capsys.readouterr().err

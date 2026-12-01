"""Summary delivery: pre-signed link, write-once report upload, ntfy, fallbacks."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

import argparse
import logging
import shutil
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest

from fplt.automation.notify import notify
from fplt.cli import main
from fplt.data import remote as remote_mod
from fplt.data.remote import MAX_PRESIGN, Remote, RemoteError, presign_get
from fplt.loop import exp_delivery, exp_report_cli, runner
from fplt.loop.exp_delivery import send_summary, upload_report
from fplt.settings import Settings, get_settings
from fplt.utils.logging import redact_text
from tests.unit import test_exp_report as helpers

_URL = (
    "https://acct.r2.cloudflarestorage.com/fplt-lab/experiments/exp%3Dexp_1/"
    "results/report.html?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIDEXAMPLE%2F20261201%2Fauto%2Fs3%2Faws4_request"
    "&X-Amz-Expires=604800&X-Amz-Signature=deadbeef"
)
_TOPIC = "https://ntfy.example/secret-topic"


def _lab() -> Remote:
    return Remote(target="fplt:fplt-lab", kind="lab", env={})


class _Bucket:
    """Fake lab: records pushes and report listings, optionally presigns."""

    def __init__(self, root: Path, *, presign: str | Exception = _URL) -> None:
        self.root = root
        self.pushed: list[str] = []
        self.presign_args: list[tuple[str, timedelta]] = []
        self.presign = presign

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def lsf(_r: Remote, prefix: str, **_: Any) -> list[str]:
            base = self.root / prefix
            return [p.name for p in base.glob("*")] if base.is_dir() else []

        def push(_r: Remote, src: Path, prefix: str) -> None:
            self.pushed.append(prefix)
            shutil.copytree(src, self.root / prefix, dirs_exist_ok=True)

        def sign(_r: Remote, key: str, *, expire: timedelta) -> str:
            self.presign_args.append((key, expire))
            if isinstance(self.presign, Exception):
                raise self.presign
            return self.presign

        monkeypatch.setattr(exp_delivery, "lsf", lsf)
        monkeypatch.setattr(exp_delivery, "push", push)
        monkeypatch.setattr(exp_delivery, "presign_get", sign)


# --- presign_get ------------------------------------------------------------


def test_presign_get_runs_rclone_link_with_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake(args: list[str], *, env: dict[str, str]) -> str:
        seen.update(args=args, env=env)
        return f"\n{_URL}\n"

    monkeypatch.setattr(remote_mod, "_rclone_stdout", fake)
    lab = Remote(target="fplt:fplt-lab", kind="lab", env={"RCLONE_X": "1"})
    url = presign_get(
        lab, "/experiments/exp=exp_1/results/report.html", expire=MAX_PRESIGN
    )
    assert url == _URL
    assert seen["args"] == [
        "link",
        "fplt:fplt-lab/experiments/exp=exp_1/results/report.html",
        "--expire",
        "604800s",
    ]
    assert seen["env"] == {"RCLONE_X": "1"}  # credentials only via env


@pytest.mark.parametrize(
    "expire", [timedelta(seconds=30), MAX_PRESIGN + timedelta(seconds=1)]
)
def test_presign_get_rejects_out_of_bounds_expiry(expire: timedelta) -> None:
    with pytest.raises(ValueError, match="expire"):
        presign_get(_lab(), "experiments/x", expire=expire)


def test_presign_get_refuses_data_bucket_and_other_prefixes() -> None:
    data = Remote(target="fplt:fplt-data", kind="data", env={})
    with pytest.raises(ValueError, match="lab bucket"):
        presign_get(data, "experiments/x", expire=timedelta(hours=1))
    with pytest.raises(ValueError, match="only experiments/"):
        presign_get(_lab(), "runs/run=1/x", expire=timedelta(hours=1))


@pytest.mark.parametrize("out", ["", "not a url\n", "http://insecure/x"])
def test_presign_get_requires_https_output(
    monkeypatch: pytest.MonkeyPatch, out: str
) -> None:
    monkeypatch.setattr(remote_mod, "_rclone_stdout", lambda *_a, **_k: out)
    with pytest.raises(RemoteError, match="no https URL"):
        presign_get(_lab(), "experiments/x", expire=timedelta(hours=1))


# --- notify / redaction -----------------------------------------------------


def test_notify_click_sets_click_and_view_action_headers() -> None:
    sent: list[Request] = []
    notify(_TOPIC, "t", "body", sent.append, click=_URL)
    assert sent[0].get_header("Click") == _URL
    assert sent[0].get_header("Actions") == f"view, Open report, {_URL}"
    assert _URL.encode() not in (sent[0].data or b"")
    sent.clear()
    notify(_TOPIC, "t", "body", sent.append)
    assert sent[0].get_header("Click") is None


def test_redact_text_masks_presigned_query_params() -> None:
    out = redact_text(f"GET {_URL}")
    assert "deadbeef" not in out
    assert "AKIDEXAMPLE" not in out


# --- upload_report ----------------------------------------------------------


def test_upload_report_is_write_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = _Bucket(tmp_path)
    bucket.install(monkeypatch)
    key = upload_report(_lab(), "exp_1", "<html>one</html>")
    assert key == "experiments/exp=exp_1/results/report.html"
    assert bucket.pushed == ["experiments/exp=exp_1/results"]
    upload_report(_lab(), "exp_1", "<html>two</html>")
    assert bucket.pushed == ["experiments/exp=exp_1/results"]  # not re-pushed
    stored = tmp_path / "experiments/exp=exp_1/results/report.html"
    assert stored.read_text() == "<html>one</html>"


def test_upload_report_refuses_data_remote() -> None:
    with pytest.raises(ValueError, match="lab bucket"):
        upload_report(Remote(target="fplt:fplt-data", kind="data", env={}), "e", "x")


# --- send_summary -----------------------------------------------------------


def _send(tmp_path: Path, sent: list[Request], **kw: Any) -> bool:
    return send_summary(
        _lab(),
        tmp_path / "data",
        helpers._EXP,
        ntfy_url=_TOPIC,
        title="exp exp_1 (s): REVERT",
        spec="s",
        post=sent.append,
        **kw,
    )


def test_send_summary_posts_text_with_click_link_and_never_logs_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    helpers._no_p_experiment(tmp_path / "data")
    bucket = _Bucket(tmp_path / "lab")
    bucket.install(monkeypatch)
    sent: list[Request] = []
    assert _send(tmp_path, sent, expire=timedelta(hours=24)) is True
    assert len(sent) == 1
    req = sent[0]
    assert req.get_header("Click") == _URL
    assert req.get_header("Title") == "exp exp_1 (s): REVERT"
    body = (req.data or b"").decode()
    assert body.startswith("REVERT s\n")
    assert "http" not in body
    assert bucket.presign_args == [
        ("experiments/exp=exp_1/results/report.html", timedelta(hours=24))
    ]
    assert "deadbeef" not in caplog.text
    assert "X-Amz" not in caplog.text
    stored = tmp_path / "lab/experiments/exp=exp_1/results/report.html"
    assert "<html" in stored.read_text()


@pytest.mark.parametrize("failure", [RemoteError("x"), ValueError("y")])
def test_send_summary_degrades_to_text_only_when_presign_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    helpers._no_p_experiment(tmp_path / "data")
    _Bucket(tmp_path / "lab", presign=failure).install(monkeypatch)
    sent: list[Request] = []
    assert _send(tmp_path, sent) is True
    assert sent[0].get_header("Click") is None
    assert (sent[0].data or b"").startswith(b"REVERT s")


def test_send_summary_degrades_when_upload_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers._no_p_experiment(tmp_path / "data")

    def boom(*_: Any, **__: Any) -> Any:
        raise RemoteError("rclone is not installed")

    monkeypatch.setattr(exp_delivery, "lsf", boom)
    sent: list[Request] = []
    assert _send(tmp_path, sent) is True
    assert sent[0].get_header("Click") is None


def test_send_summary_false_without_topic_or_render(tmp_path: Path) -> None:
    sent: list[Request] = []
    helpers._no_p_experiment(tmp_path / "data")
    assert (
        send_summary(_lab(), tmp_path / "data", helpers._EXP, ntfy_url=None, title="t")
        is False
    )
    assert (
        send_summary(
            _lab(),
            tmp_path / "empty",
            "exp_nope",
            ntfy_url=_TOPIC,
            title="t",
            post=sent.append,
        )
        is False
    )
    assert sent == []


def test_send_summary_false_when_ntfy_post_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers._no_p_experiment(tmp_path / "data")
    _Bucket(tmp_path / "lab").install(monkeypatch)

    def bad_post(_r: Request) -> object:
        raise OSError("400")

    assert (
        send_summary(
            _lab(),
            tmp_path / "data",
            helpers._EXP,
            ntfy_url=_TOPIC,
            title="t",
            post=bad_post,
        )
        is False
    )


# --- publish_experiment never fails because of the report --------------------


def _publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sent: list[Request]
) -> str:
    from tests.unit import test_loop_runner as lr

    data = tmp_path / "data"
    lr._FakeBucket(tmp_path / "labroot").install(monkeypatch)
    lr._seed_experiment(data, overall="keep", run_id=None)
    return runner.publish_experiment(
        data,
        "exp_1",
        spec="2026-27-gw13-blend",
        minutes=3.0,
        lab=_lab(),
        ntfy_url=_TOPIC,
        now=lr._TS,
        post=sent.append,
        register_path=lr._register(tmp_path),
    )


def test_publish_sends_rich_summary_with_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _Bucket(tmp_path / "rep").install(monkeypatch)
    sent: list[Request] = []
    line = _publish(tmp_path, monkeypatch, sent)
    assert line == "exp exp_1 (2026-27-gw13-blend): KEEP"
    assert len(sent) == 1
    assert sent[0].get_header("Click") == _URL
    assert sent[0].get_header("Title") == line


@pytest.mark.parametrize("stage", ["render", "upload", "presign", "send"])
def test_publish_still_succeeds_and_sends_one_liner_on_report_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    bucket = _Bucket(tmp_path / "rep")
    bucket.install(monkeypatch)
    sent: list[Request] = []
    if stage == "render":
        monkeypatch.setattr(exp_delivery, "safe_render_report", lambda *_a, **_k: None)
    elif stage == "upload":
        monkeypatch.setattr(
            exp_delivery,
            "upload_report",
            lambda *_a, **_k: (_ for _ in ()).throw(RemoteError("x")),
        )
    elif stage == "presign":
        bucket.presign = RemoteError("x")
    else:

        def refuse(*_a: Any, **_k: Any) -> bool:
            raise OSError("header too large")

        monkeypatch.setattr(exp_delivery, "notify", refuse)
    line = _publish(tmp_path, monkeypatch, sent)
    assert line == "exp exp_1 (2026-27-gw13-blend): KEEP"
    if stage in ("upload", "presign"):  # text-only summary, no link
        assert sent[0].get_header("Click") is None
        assert (sent[0].data or b"").startswith(b"KEEP")
    else:
        assert any((r.data or b"").startswith(b"exp exp_1") for r in sent)


# --- CLI --------------------------------------------------------------------


def test_report_args_bounds_and_no_report() -> None:
    parser = argparse.ArgumentParser()
    exp_delivery.add_report_args(parser, no_report=True)
    args = parser.parse_args(["--report-expire-hours", "2"])
    assert exp_delivery.report_expire(args) == timedelta(hours=2)
    assert exp_delivery.report_expire(parser.parse_args(["--no-report"])) is None
    assert exp_delivery.report_expire(parser.parse_args([])) == MAX_PRESIGN
    for bad in ("999", "0", "abc"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--report-expire-hours", bad])
    plain = argparse.ArgumentParser()
    exp_delivery.add_report_args(plain)
    with pytest.raises(SystemExit):
        plain.parse_args(["--no-report"])


def test_notify_secrets_collects_set_values() -> None:
    cfg = Settings(r2_access_key_id="id", r2_secret_access_key="sec", ntfy_url=_TOPIC)  # pyright: ignore[reportCallIssue]
    assert exp_delivery.notify_secrets(cfg) == ("id", "sec", _TOPIC)
    assert exp_delivery.notify_secrets(Settings()) == ()  # pyright: ignore[reportCallIssue]


def _env(monkeypatch: pytest.MonkeyPatch, *, ntfy: bool = True) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("FPLT_LAB_BUCKET", "fplt-lab")
    monkeypatch.setenv("FPLT_DATA_BUCKET", "fplt-data")
    monkeypatch.setenv("FPLT_R2_ACCOUNT_ID", "acct")
    monkeypatch.setenv("FPLT_R2_ACCESS_KEY_ID", "key")
    monkeypatch.setenv("FPLT_R2_SECRET_ACCESS_KEY", "secret")
    if ntfy:
        monkeypatch.setenv("FPLT_NTFY_URL", _TOPIC)
    else:
        monkeypatch.delenv("FPLT_NTFY_URL", raising=False)
    get_settings.cache_clear()


def test_summary_notify_sends_through_lab_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(monkeypatch)
    helpers._no_p_experiment(tmp_path)
    seen: dict[str, Any] = {}

    def fake_send(lab: Remote, data_dir: Path, exp_id: str, **kw: Any) -> bool:
        seen.update(lab=lab, exp_id=exp_id, **kw)
        return True

    monkeypatch.setattr(exp_report_cli, "send_summary", fake_send)
    monkeypatch.setattr(exp_report_cli, "require_lab_remote", lambda _s: _lab())
    monkeypatch.setattr(exp_report_cli, "pull", lambda *_a, **_k: [])
    main(
        ["exp", "summary", helpers._EXP, "--pull", "--notify", "--spec", "dc-half-life"]
        + ["--report-expire-hours", "48", "--data-dir", str(tmp_path)]
    )
    assert seen["lab"].kind == "lab"
    assert seen["ntfy_url"] == _TOPIC
    assert seen["expire"] == timedelta(hours=48)
    assert seen["title"] == "exp exp_1 (dc-half-life): REVERT"


def test_summary_notify_requires_ntfy_url_and_reports_send_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    helpers._no_p_experiment(tmp_path)
    argv = ["exp", "summary", helpers._EXP, "--notify", "--data-dir", str(tmp_path)]
    _env(monkeypatch, ntfy=False)
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 1
    assert "FPLT_NTFY_URL" in capsys.readouterr().err
    _env(monkeypatch)
    monkeypatch.setattr(exp_report_cli, "require_lab_remote", lambda _s: _lab())
    monkeypatch.setattr(exp_report_cli, "send_summary", lambda *_a, **_k: False)
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 1
    assert "could not send" in capsys.readouterr().err


def test_publish_cli_passes_report_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.loop import exp_publish_cli

    _env(monkeypatch)
    seen: dict[str, Any] = {}

    def fake(_d: Path, _e: str, **kw: Any) -> str:
        seen.update(kw)
        return "line"

    monkeypatch.setattr(exp_publish_cli, "publish_experiment", fake)
    base = ["exp", "publish", "e", "--spec", "s", "--minutes", "1"]
    main([*base, "--data-dir", str(tmp_path), "--report-expire-hours", "6"])
    assert seen["report_expire"] == timedelta(hours=6)
    assert _TOPIC in seen["secrets"]
    main([*base, "--data-dir", str(tmp_path), "--no-report"])
    assert seen["report_expire"] is None

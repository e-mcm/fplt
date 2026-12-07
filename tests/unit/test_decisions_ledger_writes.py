"""Regression (workflow): concurrent or interrupted ledger writes lost rows.

``write_decisions`` / ``write_chip_windows`` read the whole parquet, merged
and rewrote it with no lock and no atomic replace, so two ``fplt decisions``
runs sharing a data dir could silently drop each other's rows, and a crash
mid-write left a corrupt file.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import polars as pl
import pytest

from fplt.optimise.chip_windows import ChipUseWindows
from fplt.optimise.decisions import (
    read_chip_windows,
    read_decisions,
    write_chip_windows,
    write_decisions,
)
from tests.unit.test_decisions_coverage import _decision_row


def _slow_reads(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Make the first parquet read pause so a second writer can interleave."""
    real = pl.read_parquet
    first = threading.Event()

    def slow(*args: object, **kwargs: object) -> pl.DataFrame:
        frame = real(*args, **kwargs)  # type: ignore[arg-type]
        if not first.is_set():
            first.set()
            time.sleep(0.3)
        return frame

    monkeypatch.setattr(pl, "read_parquet", slow)
    return first


def test_concurrent_decision_writes_keep_every_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_decisions(tmp_path, pl.DataFrame([_decision_row(model_id="seed")]))
    reading = _slow_reads(monkeypatch)
    slow = threading.Thread(
        target=write_decisions,
        args=(tmp_path, pl.DataFrame([_decision_row(model_id="a")])),
    )
    slow.start()
    assert reading.wait(timeout=5)
    write_decisions(tmp_path, pl.DataFrame([_decision_row(model_id="b")]))
    slow.join(timeout=10)
    assert sorted(read_decisions(tmp_path)["model_id"].to_list()) == ["a", "b", "seed"]


def test_concurrent_chip_window_writes_keep_every_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    windows = {2: ChipUseWindows(no_chip=frozenset({2}))}
    write_chip_windows(
        tmp_path, model_id="seed", season="2024-25", windows_by_gw=windows
    )
    reading = _slow_reads(monkeypatch)
    slow = threading.Thread(
        target=write_chip_windows,
        kwargs={
            "root": tmp_path,
            "model_id": "a",
            "season": "2024-25",
            "windows_by_gw": windows,
        },
    )
    slow.start()
    assert reading.wait(timeout=5)
    write_chip_windows(tmp_path, model_id="b", season="2024-25", windows_by_gw=windows)
    slow.join(timeout=10)
    assert sorted(read_chip_windows(tmp_path)["model_id"].to_list()) == [
        "a",
        "b",
        "seed",
    ]


def test_failed_decision_write_leaves_previous_ledger_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_decisions(tmp_path, pl.DataFrame([_decision_row(model_id="seed")]))

    def broken(
        self: pl.DataFrame, file: object, *args: object, **kwargs: object
    ) -> None:
        Path(str(file)).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", broken)
    with pytest.raises(OSError, match="disk full"):
        write_decisions(tmp_path, pl.DataFrame([_decision_row(model_id="a")]))
    monkeypatch.undo()
    assert read_decisions(tmp_path)["model_id"].to_list() == ["seed"]

"""Pandera schema for the daily curated-store audit report (#609).

One row per check result: a named check over one staged table (and season
when the check is per season), its metric, the configured warn / fail
thresholds and the resulting status. Producer: ``fplt.data.audit.run_audit``.
"""

from __future__ import annotations

from datetime import datetime

import pandera.polars as pa

AUDIT_STATUSES = ("ok", "warn", "fail")


class DataAuditSchema(pa.DataFrameModel):
    """One curated-store audit check result.

    ``season`` is null for checks over a whole table. A metric above
    ``warn_threshold`` is ``warn``; above ``fail_threshold`` it is ``fail``.
    ``available_at`` is the audit run time (UTC) that every window is
    anchored on.
    """

    check: str
    table: str
    season: str = pa.Field(nullable=True)
    metric: float
    warn_threshold: float
    fail_threshold: float
    status: str = pa.Field(isin=list(AUDIT_STATUSES))
    detail: str
    available_at: datetime
    schema_version: int = pa.Field(ge=1)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["check", "table", "season", "available_at"]  # noqa: RUF012

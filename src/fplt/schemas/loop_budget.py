"""Weekly experiment budget ledger (``status/experiments/budget.json``, loop #447)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

BUDGET_SCHEMA_VERSION = 1


class BudgetRun(BaseModel):
    """One recorded runner execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str = Field(min_length=1)
    spec: str = Field(min_length=1)
    minutes: float = Field(ge=0.0)
    finished_at: datetime


class BudgetLedger(BaseModel):
    """Runs grouped by ISO week (``YYYY-Www``); minutes are summed on read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=BUDGET_SCHEMA_VERSION, ge=1)
    weeks: dict[str, list[BudgetRun]] = Field(
        default_factory=dict[str, list[BudgetRun]]
    )

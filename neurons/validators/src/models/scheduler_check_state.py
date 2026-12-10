from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime
from sqlmodel import Field, SQLModel


class SchedulerCheckState(SQLModel, table=True):
    """The past of one scheduler check on one target: its verdict, memory and when it is due again."""

    __tablename__ = "scheduler_check_state"

    target_id: str = Field(primary_key=True)
    check_name: str = Field(primary_key=True)
    executor_id: str = Field(index=True)
    family: str
    verdict: str | None = None
    reason: str | None = None
    memory: Any | None = Field(default=None, sa_type=JSON)
    evidence: Any | None = Field(default=None, sa_type=JSON)
    spec_values: Any | None = Field(default=None, sa_type=JSON)    # what the check adds to the published specs
    checked_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))    # last decision of any verdict
    verdict_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))    # last decision of ok or failed
    next_due_at: datetime = Field(sa_type=DateTime(timezone=True))
    start_blocker: str | None = None    # why the check, though due, is not started
    blocked_since: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))

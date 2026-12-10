from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import JSON, Column, DateTime
from sqlmodel import Field, SQLModel


class ValidationObservation(SQLModel, table=True):
    __tablename__ = "validation_observation"

    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    source: str
    observed_at: datetime = Field(default_factory=lambda: datetime.now(UTC), sa_column=Column(DateTime(timezone=True), nullable=False))
    payload: dict = Field(sa_column=Column(JSON, nullable=False))

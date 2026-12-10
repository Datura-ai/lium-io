import logging
from datetime import UTC, datetime
from typing import Any

from pydantic import TypeAdapter, ValidationError
from scheduler.checks.base import Check, Decision, StartBlocker, Verdict
from scheduler.due_checks import CheckRow, DueCheck
from sqlmodel import col, select

from daos.base import BaseDao
from models.scheduler_check_state import SchedulerCheckState

logger = logging.getLogger(__name__)


def convert_epoch_seconds_to_datetime(epoch_seconds: float) -> datetime:
    return datetime.fromtimestamp(epoch_seconds, UTC)


def convert_datetime_to_epoch_seconds(moment: datetime) -> float:
    # sqlite gives the stored UTC value back without a zone; Postgres gives it back with one, not always UTC
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC).timestamp()
    return moment.timestamp()


def dump_to_json_value(value: Any | None) -> Any | None:
    return None if value is None else TypeAdapter(type(value)).dump_python(value, mode="json")


def convert_stored_word_to_start_blocker(stored_word: str | None) -> StartBlocker | None:
    # a word this version does not know reads as not blocked
    if stored_word is None:
        return None
    try:
        return StartBlocker(stored_word)
    except ValueError:
        return None


def build_state(due_check: DueCheck, next_due_at: datetime) -> SchedulerCheckState:
    return SchedulerCheckState(
        target_id=due_check.target.target_id,
        check_name=due_check.check.name,
        executor_id=due_check.target.executor_id,
        family=due_check.check.family,
        next_due_at=next_due_at,
    )


class SchedulerCheckStateDao(BaseDao):
    """The scheduler's `CheckTable`: one row per check per target in the validator database."""

    def __init__(self, checks: list[Check]) -> None:
        self.check_by_name: dict[str, Check] = {check.name: check for check in checks}

    async def load_rows(self) -> dict[tuple[str, str], CheckRow]:
        # rows of the registered checks only; a removed check keeps its rows but is not loaded
        async with self.get_session() as session:
            states = (
                await session.exec(
                    select(SchedulerCheckState).where(col(SchedulerCheckState.check_name).in_(self.check_by_name))
                )
            ).all()
        return {(state.target_id, state.check_name): self.convert_state_to_row(state) for state in states}

    def convert_state_to_row(self, state: SchedulerCheckState) -> CheckRow:
        memory_type = self.check_by_name[state.check_name].memory_type
        memory = None
        if memory_type is not None and state.memory is not None:
            try:
                memory = TypeAdapter(memory_type).validate_python(state.memory)
            except ValidationError:
                # one unreadable row must not stop every pass; the check starts over without memory
                logger.exception("memory not readable: check=%s target=%s", state.check_name, state.target_id)
        return CheckRow(
            verdict=Verdict(state.verdict) if state.verdict is not None else None,
            verdict_at=convert_datetime_to_epoch_seconds(state.verdict_at) if state.verdict_at is not None else None,
            memory=memory,
            next_due_at=convert_datetime_to_epoch_seconds(state.next_due_at),
            start_blocker=convert_stored_word_to_start_blocker(state.start_blocker),
        )

    async def save_finished(self, due_check: DueCheck, decision: Decision | None, next_due_at: float) -> None:
        # creates the row on the first finish; without a decision only the schedule moves and the previous verdict stands
        next_due_at_datetime = convert_epoch_seconds_to_datetime(next_due_at)
        async with self.get_session() as session:
            state = await session.get(SchedulerCheckState, (due_check.target.target_id, due_check.check.name))
            if state is None:
                state = build_state(due_check, next_due_at_datetime)
            state.next_due_at = next_due_at_datetime
            state.start_blocker = None
            state.blocked_since = None
            if decision is not None:
                now = datetime.now(UTC)
                state.checked_at = now
                state.memory = dump_to_json_value(decision.next_memory)
                state.evidence = dump_to_json_value(decision.evidence)
                if decision.verdict is not Verdict.UNKNOWN:
                    state.spec_values = decision.spec_values
                    state.verdict_at = now
                    state.verdict = decision.verdict
                    state.reason = decision.reason
            session.add(state)

    async def save_blocked(self, due_check: DueCheck, start_blocker: StartBlocker, blocked_at: float) -> None:
        # a check never run before gets its row here, due at once; an existing row keeps everything but the block
        blocked_at_datetime = convert_epoch_seconds_to_datetime(blocked_at)
        async with self.get_session() as session:
            state = await session.get(SchedulerCheckState, (due_check.target.target_id, due_check.check.name))
            if state is None:
                state = build_state(due_check, blocked_at_datetime)
            state.start_blocker = start_blocker
            if state.blocked_since is None:
                state.blocked_since = blocked_at_datetime
            session.add(state)

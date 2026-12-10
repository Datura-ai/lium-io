from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import patch

import pytest
import pytest_asyncio
from scheduler.checks.base import Check, Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.due_checks import DueCheck
from scheduler.targets import Node
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from daos.scheduler_check_state import SchedulerCheckStateDao, convert_datetime_to_epoch_seconds
from models.scheduler_check_state import SchedulerCheckState

NEXT_DUE_AT = 1_800_000_600.0
BLOCKED_AT = 1_800_000_000.0


@dataclass(frozen=True)
class FakeMemory:
    seen_at: datetime
    count: int


@dataclass(frozen=True)
class FakeEvidence:
    used_percent: float


class FakeCheckWithMemory(Check):
    name = "fake_with_memory"
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE
    memory_type = FakeMemory


class FakeCheckWithoutMemory(Check):
    name = "fake_without_memory"
    family = Family.PORTS
    target_kind = TargetKind.IDLE_NODE


NODE = Node(
    executor_id="executor-1",
    miner_hotkey="miner-1",
    public_address="203.0.113.7",
    is_rented=False,
    rented_pods=(),
)
MEMORY = FakeMemory(seen_at=datetime(2026, 12, 9, 20, 0, tzinfo=UTC), count=3)


@pytest_asyncio.fixture
async def session_maker() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    with patch("daos.base.AsyncSessionMaker", maker):
        yield maker
    await engine.dispose()


@pytest.fixture
def dao(session_maker) -> SchedulerCheckStateDao:
    return SchedulerCheckStateDao(checks=[FakeCheckWithMemory(), FakeCheckWithoutMemory()])


async def get_state(session_maker, check_name: str) -> SchedulerCheckState:
    async with session_maker() as session:
        return await session.get(SchedulerCheckState, (NODE.target_id, check_name))


@pytest.mark.asyncio
async def test_load_rows_returns_nothing_for_empty_table(dao):
    # Arrange / Act
    rows = await dao.load_rows()

    # Assert
    assert rows == {}


@pytest.mark.asyncio
async def test_save_finished_creates_the_row_on_the_first_finish(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)

    # Act
    await dao.save_finished(due_check, None, NEXT_DUE_AT)
    rows = await dao.load_rows()

    # Assert
    assert (await get_state(session_maker, "fake_without_memory")).executor_id == NODE.executor_id
    row = rows[(NODE.target_id, "fake_without_memory")]
    assert row.next_due_at == NEXT_DUE_AT
    assert row.memory is None


@pytest.mark.asyncio
async def test_save_finished_with_ok_sets_verdict_evidence_and_schedule(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithMemory(), NODE, [], None)
    decision = Decision(verdict=Verdict.OK, next_memory=MEMORY, evidence=FakeEvidence(used_percent=42.5))

    # Act
    await dao.save_finished(due_check, decision, NEXT_DUE_AT)

    # Assert
    state = await get_state(session_maker, "fake_with_memory")
    assert state.verdict == Verdict.OK
    assert state.reason is None
    assert state.verdict_at is not None
    assert state.checked_at is not None
    assert state.evidence == {"used_percent": 42.5}
    row = (await dao.load_rows())[(NODE.target_id, "fake_with_memory")]
    assert row.next_due_at == NEXT_DUE_AT


@pytest.mark.asyncio
async def test_save_finished_with_failed_sets_verdict_and_reason(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)

    # Act
    await dao.save_finished(due_check, Decision(verdict=Verdict.FAILED, reason="port_closed"), NEXT_DUE_AT)

    # Assert
    state = await get_state(session_maker, "fake_without_memory")
    assert state.verdict == Verdict.FAILED
    assert state.reason == "port_closed"
    assert state.verdict_at is not None


@pytest.mark.asyncio
async def test_save_finished_with_unknown_keeps_previous_verdict_and_updates_memory(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithMemory(), NODE, [], None)
    await dao.save_finished(due_check, Decision(verdict=Verdict.FAILED, reason="disk_full"), NEXT_DUE_AT)
    verdict_at_before = (await get_state(session_maker, "fake_with_memory")).verdict_at

    # Act
    await dao.save_finished(
        due_check, Decision(verdict=Verdict.UNKNOWN, reason="ignored", next_memory=MEMORY), NEXT_DUE_AT
    )

    # Assert
    state = await get_state(session_maker, "fake_with_memory")
    assert state.verdict == Verdict.FAILED
    assert state.reason == "disk_full"
    assert state.verdict_at == verdict_at_before
    assert (await dao.load_rows())[(NODE.target_id, "fake_with_memory")].memory == MEMORY


@pytest.mark.asyncio
async def test_save_finished_with_same_verdict_moves_verdict_at(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)
    await dao.save_finished(due_check, Decision(verdict=Verdict.FAILED, reason="port_closed"), NEXT_DUE_AT)
    state_before = await get_state(session_maker, "fake_without_memory")

    # Act
    await dao.save_finished(due_check, Decision(verdict=Verdict.FAILED, reason="port_closed"), NEXT_DUE_AT)

    # Assert
    state = await get_state(session_maker, "fake_without_memory")
    assert state.verdict_at > state_before.verdict_at
    assert state.checked_at > state_before.checked_at


@pytest.mark.asyncio
async def test_save_finished_with_changed_verdict_moves_verdict_at(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)
    await dao.save_finished(due_check, Decision(verdict=Verdict.FAILED, reason="port_closed"), NEXT_DUE_AT)
    state_before = await get_state(session_maker, "fake_without_memory")

    # Act
    await dao.save_finished(due_check, Decision(verdict=Verdict.OK), NEXT_DUE_AT)

    # Assert
    state = await get_state(session_maker, "fake_without_memory")
    assert state.verdict == Verdict.OK
    assert state.verdict_at > state_before.verdict_at


@pytest.mark.asyncio
async def test_save_finished_without_decision_only_moves_schedule(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithMemory(), NODE, [], None)
    await dao.save_finished(due_check, Decision(verdict=Verdict.OK, next_memory=MEMORY), NEXT_DUE_AT)
    state_before = await get_state(session_maker, "fake_with_memory")

    # Act
    await dao.save_finished(due_check, None, NEXT_DUE_AT + 600)

    # Assert
    state = await get_state(session_maker, "fake_with_memory")
    assert state.verdict == Verdict.OK
    assert state.checked_at == state_before.checked_at
    assert state.verdict_at == state_before.verdict_at
    assert state.memory == state_before.memory
    assert (await dao.load_rows())[(NODE.target_id, "fake_with_memory")].next_due_at == NEXT_DUE_AT + 600


@pytest.mark.asyncio
async def test_load_rows_parses_dataclass_memory_with_datetime(dao):
    # Arrange
    due_check = DueCheck(FakeCheckWithMemory(), NODE, [], None)
    await dao.save_finished(due_check, Decision(verdict=Verdict.OK, next_memory=MEMORY), NEXT_DUE_AT)

    # Act
    rows = await dao.load_rows()

    # Assert
    memory = rows[(NODE.target_id, "fake_with_memory")].memory
    assert memory == MEMORY
    assert isinstance(memory.seen_at, datetime)


@pytest.mark.asyncio
async def test_load_rows_returns_the_saved_verdict(dao):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)
    await dao.save_finished(due_check, Decision(verdict=Verdict.FAILED, reason="some_reason"), NEXT_DUE_AT)

    # Act
    rows = await dao.load_rows()

    # Assert
    assert rows[(NODE.target_id, due_check.check.name)].verdict is Verdict.FAILED


@pytest.mark.asyncio
async def test_load_rows_returns_no_verdict_for_a_row_that_never_got_a_decision(dao):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)
    await dao.save_finished(due_check, None, NEXT_DUE_AT)

    # Act
    rows = await dao.load_rows()

    # Assert
    assert rows[(NODE.target_id, due_check.check.name)].verdict is None


@pytest.mark.asyncio
async def test_load_rows_skips_rows_of_unregistered_check(dao, session_maker):
    # Arrange
    await dao.save_finished(DueCheck(FakeCheckWithMemory(), NODE, [], None), None, NEXT_DUE_AT)
    dao_without_that_check = SchedulerCheckStateDao(checks=[FakeCheckWithoutMemory()])

    # Act
    rows = await dao_without_that_check.load_rows()

    # Assert
    assert rows == {}


@pytest.mark.asyncio
async def test_load_rows_loads_a_row_with_unreadable_memory_without_memory(dao, session_maker):
    # Arrange
    await dao.save_finished(DueCheck(FakeCheckWithMemory(), NODE, [], None), None, NEXT_DUE_AT)
    async with session_maker() as session:
        state = await session.get(SchedulerCheckState, (NODE.target_id, "fake_with_memory"))
        state.memory = {"count": "not a number"}
        session.add(state)
        await session.commit()

    # Act
    rows = await dao.load_rows()

    # Assert
    row = rows[(NODE.target_id, "fake_with_memory")]
    assert row.memory is None
    assert row.next_due_at == NEXT_DUE_AT


@pytest.mark.asyncio
async def test_save_blocked_creates_a_row_that_is_due_at_the_time_of_the_block(dao):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)

    # Act
    await dao.save_blocked(due_check, StartBlocker.NO_TELEMETRY, BLOCKED_AT)

    # Assert
    row = (await dao.load_rows())[(NODE.target_id, "fake_without_memory")]
    assert row.start_blocker is StartBlocker.NO_TELEMETRY
    assert row.next_due_at == BLOCKED_AT
    assert row.verdict is None


@pytest.mark.asyncio
async def test_save_blocked_sets_the_time_of_the_first_block(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)

    # Act
    await dao.save_blocked(due_check, StartBlocker.NO_TELEMETRY, BLOCKED_AT)

    # Assert
    state = await get_state(session_maker, "fake_without_memory")
    assert convert_datetime_to_epoch_seconds(state.blocked_since) == BLOCKED_AT


@pytest.mark.asyncio
async def test_save_blocked_with_another_blocker_keeps_the_time_of_the_first_block(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)
    await dao.save_blocked(due_check, StartBlocker.NO_TELEMETRY, BLOCKED_AT)

    # Act
    await dao.save_blocked(due_check, StartBlocker.DISK_NOT_HEALTHY, BLOCKED_AT + 60)

    # Assert
    state = await get_state(session_maker, "fake_without_memory")
    assert state.start_blocker == StartBlocker.DISK_NOT_HEALTHY
    assert convert_datetime_to_epoch_seconds(state.blocked_since) == BLOCKED_AT


@pytest.mark.asyncio
async def test_save_blocked_keeps_the_verdict_the_memory_and_the_due_time_of_an_existing_row(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithMemory(), NODE, [], None)
    decision = Decision(verdict=Verdict.FAILED, reason="disk_full", next_memory=MEMORY)
    await dao.save_finished(due_check, decision, NEXT_DUE_AT)
    state_before = await get_state(session_maker, "fake_with_memory")

    # Act
    await dao.save_blocked(due_check, StartBlocker.DISK_NOT_HEALTHY, BLOCKED_AT)

    # Assert
    state = await get_state(session_maker, "fake_with_memory")
    assert state.model_dump(exclude={"start_blocker", "blocked_since"}) == state_before.model_dump(
        exclude={"start_blocker", "blocked_since"}
    )


@pytest.mark.asyncio
async def test_save_finished_clears_the_block(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)
    await dao.save_blocked(due_check, StartBlocker.NO_TELEMETRY, BLOCKED_AT)

    # Act
    await dao.save_finished(due_check, None, NEXT_DUE_AT)

    # Assert
    state = await get_state(session_maker, "fake_without_memory")
    assert state.start_blocker is None
    assert state.blocked_since is None


@pytest.mark.asyncio
async def test_load_rows_reads_a_stored_blocker_this_version_does_not_know_as_not_blocked(dao, session_maker):
    # Arrange
    await dao.save_blocked(DueCheck(FakeCheckWithoutMemory(), NODE, [], None), StartBlocker.NO_TELEMETRY, BLOCKED_AT)
    async with session_maker() as session:
        state = await session.get(SchedulerCheckState, (NODE.target_id, "fake_without_memory"))
        state.start_blocker = "a_blocker_of_a_later_version"
        session.add(state)
        await session.commit()

    # Act
    rows = await dao.load_rows()

    # Assert
    assert rows[(NODE.target_id, "fake_without_memory")].start_blocker is None


def test_an_aware_datetime_in_another_zone_converts_to_its_own_moment():
    # Arrange
    moment = datetime(2026, 12, 9, 23, 0, tzinfo=timezone(timedelta(hours=4)))

    # Act
    epoch_seconds = convert_datetime_to_epoch_seconds(moment)

    # Assert
    assert epoch_seconds == datetime(2026, 12, 9, 19, 0, tzinfo=UTC).timestamp()


def test_a_naive_datetime_is_read_as_utc():
    # Arrange
    moment = datetime(2026, 12, 9, 19, 0)

    # Act
    epoch_seconds = convert_datetime_to_epoch_seconds(moment)

    # Assert
    assert epoch_seconds == datetime(2026, 12, 9, 19, 0, tzinfo=UTC).timestamp()


@pytest.mark.asyncio
async def test_save_finished_keeps_the_spec_values_of_the_last_decision_when_a_run_decides_nothing(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)
    spec_values = {"tdx_host_supported": True}
    await dao.save_finished(due_check, Decision(verdict=Verdict.OK, spec_values=spec_values), NEXT_DUE_AT)

    # Act
    await dao.save_finished(due_check, None, NEXT_DUE_AT + 600)

    # Assert
    assert (await get_state(session_maker, "fake_without_memory")).spec_values == spec_values


@pytest.mark.asyncio
async def test_save_finished_with_unknown_keeps_the_spec_values_of_the_last_verdict(dao, session_maker):
    # Arrange
    due_check = DueCheck(FakeCheckWithoutMemory(), NODE, [], None)
    spec_values = {"tdx_host_supported": True}
    await dao.save_finished(due_check, Decision(verdict=Verdict.OK, spec_values=spec_values), NEXT_DUE_AT)

    # Act
    await dao.save_finished(due_check, Decision(verdict=Verdict.UNKNOWN), NEXT_DUE_AT)

    # Assert
    assert (await get_state(session_maker, "fake_without_memory")).spec_values == spec_values

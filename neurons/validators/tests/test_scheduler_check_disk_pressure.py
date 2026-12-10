import pytest
from scheduler.checks.base import Decision, StartBlocker, Verdict
from scheduler.checks.disk_pressure import (
    DiskPressureCheck,
    DiskPressureEvidence,
    DiskPressureFailure,
)
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.checks.registry_pull import RegistryPullCheck
from scheduler.commands.disk_pressure import DiskPressureReading, ReadDiskPressure
from scheduler.due_checks import CheckRow
from scheduler.start_conditions import get_start_blocker
from scheduler_factories import CHECKED_AT, NODE, TELEMETRY_READING, build_check_input

from services.task.host_disk import DISK_PRESSURE_SYNCFS_SECONDS, SYNCFS_POLL_SECONDS


def decide_disk_pressure(sync_seconds: float | None) -> Decision:
    disk_pressure = DiskPressureReading(sync_seconds=sync_seconds, dirty_kb=2048, writeback_kb=64)
    return DiskPressureCheck().decide_verdict(build_check_input({ReadDiskPressure: disk_pressure}))


def get_registry_pull_start_blocker(disk_check_verdict: Verdict, disk_check_name: str) -> StartBlocker | None:
    # both disk checks stand freshly ok on the answering node, except the named one, which has the given verdict
    rows = {
        (NODE.executor_id, check_name): CheckRow(
            verdict=Verdict.OK, verdict_at=CHECKED_AT, memory=None, next_due_at=CHECKED_AT + 60
        )
        for check_name in (DiskSpaceCheck.name, DiskPressureCheck.name)
    }
    rows[(NODE.executor_id, disk_check_name)] = CheckRow(
        verdict=disk_check_verdict, verdict_at=CHECKED_AT, memory=None, next_due_at=CHECKED_AT + 60
    )
    return get_start_blocker(RegistryPullCheck(), NODE, TELEMETRY_READING, rows, CHECKED_AT)


def test_a_sync_within_the_threshold_is_ok():
    # Act
    decision = decide_disk_pressure(sync_seconds=DISK_PRESSURE_SYNCFS_SECONDS / 10)

    # Assert
    assert decision.verdict == Verdict.OK
    assert decision.evidence == DiskPressureEvidence(
        sync_seconds=DISK_PRESSURE_SYNCFS_SECONDS / 10, dirty_kb=2048, writeback_kb=64
    )


def test_a_slow_sync_fails():
    # Act
    decision = decide_disk_pressure(sync_seconds=DISK_PRESSURE_SYNCFS_SECONDS + 1)

    # Assert
    assert decision.verdict == Verdict.FAILED
    assert decision.reason == DiskPressureFailure.SYNC_TOO_SLOW


def test_a_sync_that_did_not_finish_fails():
    # Act
    decision = decide_disk_pressure(sync_seconds=None)

    # Assert
    assert decision.verdict == Verdict.FAILED
    assert decision.reason == DiskPressureFailure.SYNC_NOT_FINISHED
    assert decision.evidence.sync_seconds is None


def test_the_node_is_asked_to_wait_as_long_as_the_wave_waits():
    # Act
    commands = DiskPressureCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadDiskPressure(sync_wait_seconds=SYNCFS_POLL_SECONDS)]


@pytest.mark.parametrize("blocking_check_name", ["disk_space", "disk_pressure"])
def test_the_registry_pull_is_not_started_while_a_disk_check_stands_failed_on_the_node(blocking_check_name: str):
    # Act
    start_blocker = get_registry_pull_start_blocker(Verdict.FAILED, blocking_check_name)

    # Assert
    assert start_blocker is StartBlocker.DISK_NOT_HEALTHY


def test_the_registry_pull_is_started_while_both_disk_checks_stand_ok():
    # Act
    start_blocker = get_registry_pull_start_blocker(Verdict.OK, "disk_pressure")

    # Assert
    assert start_blocker is None

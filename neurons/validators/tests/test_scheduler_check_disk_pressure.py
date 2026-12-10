import time
from unittest.mock import Mock

import pytest
from scheduler.checks.base import CheckInput, Decision, Family, Verdict
from scheduler.checks.disk_pressure import (
    DiskPressureCheck,
    DiskPressureEvidence,
    DiskPressureFailure,
)
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.checks.registry_pull import RegistryPullCheck
from scheduler.commands.disk_pressure import DiskPressureReading, ReadDiskPressure
from scheduler.core import CheckRow, Scheduler
from scheduler.targets import Node

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.task.host_disk import DISK_PRESSURE_SYNCFS_SECONDS, SYNCFS_POLL_SECONDS

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())


def decide_disk_pressure(sync_seconds: float | None) -> Decision:
    disk_pressure = DiskPressureReading(sync_seconds=sync_seconds, dirty_kb=2048, writeback_kb=64)
    return DiskPressureCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ReadDiskPressure: disk_pressure},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=None,
            checked_at=CHECKED_AT,
        )
    )


def build_scheduler_with_checks(checks: list) -> Scheduler:
    return Scheduler(
        checks=checks,
        node_source=Mock(),
        backend_data_source=Mock(),
        check_table=Mock(),
        command_runner=Mock(),
        decision_publisher=Mock(),
        period_seconds_by_family={family: 60 for family in Family},
        task_timeout_seconds=60,
    )


def get_due_check_names(blocking_check_verdict: Verdict, blocking_check_name: str) -> list[str]:
    # the registry pull and both disk checks; the named disk check stands with the given verdict on the node
    scheduler = build_scheduler_with_checks([DiskSpaceCheck(), DiskPressureCheck(), RegistryPullCheck()])
    now = time.time()
    rows = {
        (NODE.executor_id, check_name): CheckRow(verdict=Verdict.OK, checked_at=now, memory=None, next_due_at=now + 60)
        for check_name in ("disk_space", "disk_pressure")
    }
    rows[(NODE.executor_id, blocking_check_name)] = CheckRow(
        verdict=blocking_check_verdict, checked_at=now, memory=None, next_due_at=now + 60
    )
    due_families = scheduler.get_due_families(NODE, rows, now)
    return [due_check.check.name for due_family in due_families for due_check in due_family.due_checks]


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
    due_check_names = get_due_check_names(Verdict.FAILED, blocking_check_name)

    # Assert
    assert "registry_pull" not in due_check_names


def test_the_registry_pull_is_started_while_both_disk_checks_stand_ok():
    # Act
    due_check_names = get_due_check_names(Verdict.OK, "disk_pressure")

    # Assert
    assert due_check_names == ["registry_pull"]

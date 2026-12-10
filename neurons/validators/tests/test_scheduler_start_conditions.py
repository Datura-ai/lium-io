"""DAH-8032: why a due check is not started now (src/scheduler/start_conditions.py)."""

import pytest
from scheduler.checks.base import Check, Family, StartBlocker, TargetKind, Verdict
from scheduler.checks.disk_pressure import DiskPressureCheck
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.due_checks import CheckRow
from scheduler.start_conditions import DISK_VERDICT_MAX_AGE_SECONDS, get_start_blocker, is_disk_healthy
from scheduler_factories import CHECKED_AT, NODE, TELEMETRY_READING

NOW = CHECKED_AT


class CheckWithoutStartBlockers(Check):
    name = "without_start_blockers"
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE


class CheckNeedingTelemetry(Check):
    name = "needing_telemetry"
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (StartBlocker.NO_TELEMETRY,)


class CheckNeedingHealthyDisk(Check):
    name = "needing_healthy_disk"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (StartBlocker.DISK_NOT_HEALTHY,)


class CheckNeedingTelemetryAndHealthyDisk(Check):
    name = "needing_telemetry_and_healthy_disk"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (StartBlocker.NO_TELEMETRY, StartBlocker.DISK_NOT_HEALTHY)


def build_disk_row(verdict: Verdict = Verdict.OK, checked_seconds_ago: float = 60.0) -> CheckRow:
    return CheckRow(verdict=verdict, verdict_at=NOW - checked_seconds_ago, memory=None, next_due_at=NOW + 60)


def build_disk_rows(
    executor_id: str = NODE.executor_id,
    disk_space_row: CheckRow | None = None,
    disk_pressure_row: CheckRow | None = None,
) -> dict[tuple[str, str], CheckRow]:
    # both disk checks stand freshly ok on the node unless the test gives another row
    return {
        (executor_id, DiskSpaceCheck.name): disk_space_row or build_disk_row(),
        (executor_id, DiskPressureCheck.name): disk_pressure_row or build_disk_row(),
    }


def test_a_check_without_start_blockers_is_not_blocked_on_a_silent_node_with_no_rows():
    # Act
    start_blocker = get_start_blocker(CheckWithoutStartBlockers(), NODE, None, {}, NOW)

    # Assert
    assert start_blocker is None


def test_a_check_needing_telemetry_is_blocked_on_a_silent_node():
    # Act
    start_blocker = get_start_blocker(CheckNeedingTelemetry(), NODE, None, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.NO_TELEMETRY


def test_a_check_needing_telemetry_is_not_blocked_on_an_answering_node():
    # Act
    start_blocker = get_start_blocker(CheckNeedingTelemetry(), NODE, TELEMETRY_READING, {}, NOW)

    # Assert
    assert start_blocker is None


def test_a_check_needing_a_healthy_disk_is_blocked_while_the_node_has_no_disk_rows():
    # Act
    start_blocker = get_start_blocker(CheckNeedingHealthyDisk(), NODE, TELEMETRY_READING, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.DISK_NOT_HEALTHY


def test_a_check_needing_a_healthy_disk_is_blocked_while_only_one_disk_check_has_a_row():
    # Arrange
    rows = {(NODE.executor_id, DiskSpaceCheck.name): build_disk_row()}

    # Act
    start_blocker = get_start_blocker(CheckNeedingHealthyDisk(), NODE, TELEMETRY_READING, rows, NOW)

    # Assert
    assert start_blocker is StartBlocker.DISK_NOT_HEALTHY


def test_a_check_needing_a_healthy_disk_is_blocked_while_the_disk_space_check_stands_failed():
    # Arrange
    rows = build_disk_rows(disk_space_row=build_disk_row(Verdict.FAILED))

    # Act
    start_blocker = get_start_blocker(CheckNeedingHealthyDisk(), NODE, TELEMETRY_READING, rows, NOW)

    # Assert
    assert start_blocker is StartBlocker.DISK_NOT_HEALTHY


def test_a_check_needing_a_healthy_disk_is_blocked_while_the_disk_pressure_check_stands_failed():
    # Arrange
    rows = build_disk_rows(disk_pressure_row=build_disk_row(Verdict.FAILED))

    # Act
    start_blocker = get_start_blocker(CheckNeedingHealthyDisk(), NODE, TELEMETRY_READING, rows, NOW)

    # Assert
    assert start_blocker is StartBlocker.DISK_NOT_HEALTHY


def test_a_check_needing_a_healthy_disk_is_blocked_by_an_ok_older_than_the_max_age():
    # Arrange
    rows = build_disk_rows(disk_pressure_row=build_disk_row(checked_seconds_ago=DISK_VERDICT_MAX_AGE_SECONDS + 1))

    # Act
    start_blocker = get_start_blocker(CheckNeedingHealthyDisk(), NODE, TELEMETRY_READING, rows, NOW)

    # Assert
    assert start_blocker is StartBlocker.DISK_NOT_HEALTHY


def test_a_check_needing_a_healthy_disk_is_not_blocked_while_both_disk_checks_stand_freshly_ok():
    # Arrange
    rows = build_disk_rows()

    # Act
    start_blocker = get_start_blocker(CheckNeedingHealthyDisk(), NODE, TELEMETRY_READING, rows, NOW)

    # Assert
    assert start_blocker is None


def test_fresh_ok_disk_rows_of_another_node_do_not_make_the_disk_healthy():
    # Arrange
    rows = build_disk_rows(executor_id="executor-other")

    # Act
    is_healthy = is_disk_healthy(NODE, rows, NOW)

    # Assert
    assert is_healthy is False


@pytest.mark.parametrize("checked_seconds_ago", [0.0, DISK_VERDICT_MAX_AGE_SECONDS])
def test_the_disk_is_healthy_while_both_ok_verdicts_are_within_the_max_age(checked_seconds_ago: float):
    # Arrange
    rows = build_disk_rows(
        disk_space_row=build_disk_row(checked_seconds_ago=checked_seconds_ago),
        disk_pressure_row=build_disk_row(checked_seconds_ago=checked_seconds_ago),
    )

    # Act
    is_healthy = is_disk_healthy(NODE, rows, NOW)

    # Assert
    assert is_healthy is True


def test_the_first_declared_blocker_that_holds_is_the_one_returned():
    # Act
    start_blocker = get_start_blocker(CheckNeedingTelemetryAndHealthyDisk(), NODE, None, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.NO_TELEMETRY

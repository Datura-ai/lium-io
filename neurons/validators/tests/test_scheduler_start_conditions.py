"""DAH-8032: why a due check is not started now (src/scheduler/start_conditions.py)."""

import dataclasses
from datetime import UTC, datetime

import pytest
from scheduler.checks.base import Check, Family, StartBlocker, TargetKind, Verdict
from scheduler.checks.disk_pressure import DiskPressureCheck
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.due_checks import CheckRow
from scheduler.checks.registry_pull import RegistryPullCheck
from scheduler.checks.sysbox_runtime import SysboxRuntimeCheck
from scheduler.commands.node_telemetry import ContainerReading, GpuTelemetryReading, NodeTelemetryReading
from scheduler.start_conditions import (
    CONTAINER_JUST_STARTED_SECONDS,
    DISK_VERDICT_MAX_AGE_SECONDS,
    get_start_blocker,
    is_disk_healthy,
)
from scheduler_factories import (
    CHECKED_AT,
    CONTAINER_READING,
    NODE,
    TELEMETRY_READING,
    build_telemetry_with_containers,
)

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


class CheckNeedingSettledContainers(Check):
    name = "needing_settled_containers"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (StartBlocker.CONTAINER_JUST_STARTED,)


class CheckNeedingNoRunningProbeContainer(Check):
    name = "needing_no_running_probe_container"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (StartBlocker.PROBE_CONTAINER_RUNNING,)


class CheckNeedingNoRentalContainer(Check):
    name = "needing_no_rental_container"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (StartBlocker.RENTAL_CONTAINER_PRESENT,)


def build_container(
    name: str = "pod-1", state: str = "running", started_seconds_ago: float | None = 3600.0
) -> ContainerReading:
    # a long-running rental container unless the test says otherwise; None = never started
    started_at = None
    if started_seconds_ago is not None:
        started_at = datetime.fromtimestamp(NOW - started_seconds_ago, UTC)
    return dataclasses.replace(CONTAINER_READING, name=name, state=state, started_at=started_at)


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


def test_a_check_needing_settled_containers_is_blocked_by_a_container_started_within_the_window():
    # Arrange
    telemetry = build_telemetry_with_containers(
        (build_container(), build_container("pod-2", started_seconds_ago=CONTAINER_JUST_STARTED_SECONDS - 1))
    )

    # Act
    start_blocker = get_start_blocker(CheckNeedingSettledContainers(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.CONTAINER_JUST_STARTED


def test_a_check_needing_settled_containers_is_blocked_by_a_just_started_container_that_already_exited():
    # Arrange
    telemetry = build_telemetry_with_containers((build_container(state="exited", started_seconds_ago=5.0),))

    # Act
    start_blocker = get_start_blocker(CheckNeedingSettledContainers(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.CONTAINER_JUST_STARTED


def test_a_check_needing_settled_containers_is_not_blocked_by_a_container_started_at_the_edge_of_the_window():
    # Arrange
    telemetry = build_telemetry_with_containers(
        (build_container(started_seconds_ago=CONTAINER_JUST_STARTED_SECONDS),)
    )

    # Act
    start_blocker = get_start_blocker(CheckNeedingSettledContainers(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


def test_a_check_needing_settled_containers_is_not_blocked_by_a_never_started_container():
    # Arrange
    telemetry = build_telemetry_with_containers((build_container(state="created", started_seconds_ago=None),))

    # Act
    start_blocker = get_start_blocker(CheckNeedingSettledContainers(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


def test_a_check_needing_settled_containers_is_not_blocked_on_a_node_without_containers():
    # Arrange
    telemetry = build_telemetry_with_containers(())

    # Act
    start_blocker = get_start_blocker(CheckNeedingSettledContainers(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


PROBE_CONTAINER_NAMES = [
    "lium_capability_check_4242_a1b2c3",
    "lium_storage_check_4242_a1b2c3",
    "lium_egress_probe_4242_1765000000",
    "port_test_liumd_0a1b2c3d",
]


@pytest.mark.parametrize("container_name", PROBE_CONTAINER_NAMES)
def test_a_check_needing_no_running_probe_container_is_blocked_by_a_running_probe_container(container_name: str):
    # Arrange
    telemetry = build_telemetry_with_containers((build_container(), build_container(container_name, "running")))

    # Act
    start_blocker = get_start_blocker(CheckNeedingNoRunningProbeContainer(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.PROBE_CONTAINER_RUNNING


@pytest.mark.parametrize("container_name", PROBE_CONTAINER_NAMES)
@pytest.mark.parametrize("state", ["exited", "created", "dead"])
def test_a_check_needing_no_running_probe_container_is_not_blocked_by_a_probe_container_left_behind(
    container_name: str, state: str
):
    # Arrange
    telemetry = build_telemetry_with_containers((build_container(container_name, state),))

    # Act
    start_blocker = get_start_blocker(CheckNeedingNoRunningProbeContainer(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


@pytest.mark.parametrize("container_name", ["pod-1", "filler_engy_1", "lium_cache_sweep", "my_lium_capability_check_1"])
def test_a_check_needing_no_running_probe_container_is_not_blocked_by_other_containers(container_name: str):
    # Arrange
    telemetry = build_telemetry_with_containers((build_container(container_name),))

    # Act
    start_blocker = get_start_blocker(CheckNeedingNoRunningProbeContainer(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


@pytest.mark.parametrize("state", ["running", "exited", "created"])
def test_a_check_needing_no_rental_container_is_blocked_by_a_pod_container_on_a_node_listed_idle(state: str):
    # Arrange
    telemetry = build_telemetry_with_containers((build_container("pod_4242", state),))

    # Act
    start_blocker = get_start_blocker(CheckNeedingNoRentalContainer(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.RENTAL_CONTAINER_PRESENT


def test_a_check_needing_no_rental_container_is_not_blocked_by_a_pod_container_on_a_rented_node():
    # Arrange
    rented_node = dataclasses.replace(NODE, is_rented=True)
    telemetry = build_telemetry_with_containers((build_container("pod_4242"),))

    # Act
    start_blocker = get_start_blocker(CheckNeedingNoRentalContainer(), rented_node, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


@pytest.mark.parametrize("container_name", ["filler_engy_1", "lium_cache_sweep", "my_pod_1"])
def test_a_check_needing_no_rental_container_is_not_blocked_by_other_containers(container_name: str):
    # Arrange
    telemetry = build_telemetry_with_containers((build_container(container_name),))

    # Act
    start_blocker = get_start_blocker(CheckNeedingNoRentalContainer(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


@pytest.mark.parametrize("check_type", [CheckNeedingSettledContainers, CheckNeedingNoRunningProbeContainer, CheckNeedingNoRentalContainer])
def test_an_unknown_container_list_does_not_block(check_type: type[Check]):
    # Arrange: an old daemon, or a docker that did not answer
    telemetry = build_telemetry_with_containers(None)

    # Act
    start_blocker = get_start_blocker(check_type(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


@pytest.mark.parametrize("check_type", [CheckNeedingSettledContainers, CheckNeedingNoRunningProbeContainer, CheckNeedingNoRentalContainer])
def test_the_container_blockers_alone_do_not_block_a_silent_node(check_type: type[Check]):
    # Act
    start_blocker = get_start_blocker(check_type(), NODE, None, {}, NOW)

    # Assert
    assert start_blocker is None


def test_the_registry_pull_declares_its_start_blockers_in_the_order_they_are_judged():
    # Act
    start_blockers = RegistryPullCheck.start_blockers

    # Assert
    assert start_blockers == (
        StartBlocker.NO_TELEMETRY,
        StartBlocker.DISK_NOT_HEALTHY,
        StartBlocker.DOCKER_NOT_ANSWERING,
        StartBlocker.CONTAINER_JUST_STARTED,
        StartBlocker.PROBE_CONTAINER_RUNNING,
        StartBlocker.RENTAL_CONTAINER_PRESENT,
    )


def test_a_container_probe_on_a_healthy_disk_is_blocked_by_a_just_started_container_before_a_running_probe():
    # Arrange
    telemetry = build_telemetry_with_containers(
        (build_container("lium_capability_check_4242_a1b2c3", started_seconds_ago=5.0),)
    )

    # Act
    start_blocker = get_start_blocker(SysboxRuntimeCheck(), NODE, telemetry, build_disk_rows(), NOW)

    # Assert
    assert start_blocker is StartBlocker.CONTAINER_JUST_STARTED


def test_a_container_probe_with_an_unhealthy_disk_is_blocked_by_the_disk_before_the_containers():
    # Arrange
    telemetry = build_telemetry_with_containers((build_container(started_seconds_ago=5.0),))

    # Act
    start_blocker = get_start_blocker(SysboxRuntimeCheck(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.DISK_NOT_HEALTHY


class CheckNeedingAnsweringDocker(Check):
    name = "needing_answering_docker"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (StartBlocker.DOCKER_NOT_ANSWERING,)


def test_a_check_needing_docker_is_blocked_when_the_daemon_named_an_error_instead_of_the_container_list():
    # Arrange
    telemetry = dataclasses.replace(build_telemetry_with_containers(None), docker_error="docker: no answer within 3s")

    # Act
    start_blocker = get_start_blocker(CheckNeedingAnsweringDocker(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.DOCKER_NOT_ANSWERING


def test_a_check_needing_docker_is_not_blocked_by_a_daemon_too_old_to_send_the_container_list():
    # Act
    start_blocker = get_start_blocker(CheckNeedingAnsweringDocker(), NODE, TELEMETRY_READING, {}, NOW)

    # Assert
    assert start_blocker is None


class CheckNeedingFreeGpus(Check):
    name = "needing_free_gpus"
    family = Family.GPU
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (StartBlocker.GPU_BUSY,)


def build_telemetry_with_gpu(
    utilization_percent: int | None, memory_used_mib: int | None, memory_total_mib: int | None = 24000
) -> NodeTelemetryReading:
    gpu = GpuTelemetryReading(
        index=0,
        uuid="GPU-11111111-2222-3333-4444-555555555555",
        utilization_percent=utilization_percent,
        memory_used_mib=memory_used_mib,
        memory_total_mib=memory_total_mib,
        temperature_celsius=40,
        power_draw_watts=30.0,
        power_limit_watts=300.0,
    )
    return dataclasses.replace(TELEMETRY_READING, gpus=(gpu,))


def test_a_check_needing_free_gpus_is_not_blocked_by_a_resting_card():
    # Arrange
    telemetry = build_telemetry_with_gpu(utilization_percent=0, memory_used_mib=4)

    # Act
    start_blocker = get_start_blocker(CheckNeedingFreeGpus(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


def test_a_check_needing_free_gpus_is_blocked_by_a_card_at_work():
    # Arrange
    telemetry = build_telemetry_with_gpu(utilization_percent=90, memory_used_mib=4)

    # Act
    start_blocker = get_start_blocker(CheckNeedingFreeGpus(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.GPU_BUSY


def test_a_check_needing_free_gpus_is_blocked_by_a_card_that_holds_memory():
    # Arrange
    telemetry = build_telemetry_with_gpu(utilization_percent=0, memory_used_mib=12000)

    # Act
    start_blocker = get_start_blocker(CheckNeedingFreeGpus(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is StartBlocker.GPU_BUSY


def test_a_check_needing_free_gpus_is_not_blocked_by_figures_the_driver_did_not_report():
    # Arrange
    telemetry = build_telemetry_with_gpu(utilization_percent=None, memory_used_mib=None, memory_total_mib=None)

    # Act
    start_blocker = get_start_blocker(CheckNeedingFreeGpus(), NODE, telemetry, {}, NOW)

    # Assert
    assert start_blocker is None


def test_a_check_needing_free_gpus_alone_is_not_blocked_on_a_silent_node():
    # Act
    start_blocker = get_start_blocker(CheckNeedingFreeGpus(), NODE, None, {}, NOW)

    # Assert
    assert start_blocker is None

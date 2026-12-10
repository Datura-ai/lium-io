"""Why a due check must not start right now: each condition once, judged before every start."""

from scheduler.checks.base import Check, StartBlocker, Verdict
from scheduler.checks.disk_pressure import DiskPressureCheck
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.commands.node_telemetry import NodeTelemetryReading
from scheduler.due_checks import CheckRow
from scheduler.targets import Node
from services.const import (
    EGRESS_PROBE_CONTAINER_PREFIX,
    GPU_MEMORY_UTILIZATION_LIMIT,
    GPU_UTILIZATION_LIMIT,
    POD_CONTAINER_PREFIX,
)

# an ok older than this says nothing about the disk now
DISK_VERDICT_MAX_AGE_SECONDS: float = 900.0
# a container that started within this long before the pass is still coming up
CONTAINER_JUST_STARTED_SECONDS: float = 120.0
RUNNING_CONTAINER_STATE = "running"
# the names `probe_host_capabilities/1` gives its containers, each suffixed per run
PROBE_CONTAINER_NAME_PREFIXES: tuple[str, ...] = (
    "lium_capability_check_",
    "lium_storage_check_",
    EGRESS_PROBE_CONTAINER_PREFIX,
    "port_test_liumd_",    # of `start_port_probe/1`
)


def get_start_blocker(
    check: Check,
    node: Node,
    telemetry: NodeTelemetryReading | None,
    rows: dict[tuple[str, str], CheckRow],
    now: float,
) -> StartBlocker | None:
    # the first of the check's own blockers that holds on this node right now
    for start_blocker in check.start_blockers:
        if start_blocker is StartBlocker.NO_TELEMETRY and telemetry is None:
            return start_blocker
        if start_blocker is StartBlocker.DISK_NOT_HEALTHY and not is_disk_healthy(node, rows, now):
            return start_blocker
        if start_blocker is StartBlocker.DOCKER_NOT_ANSWERING and is_docker_not_answering(telemetry):
            return start_blocker
        if start_blocker is StartBlocker.CONTAINER_JUST_STARTED and has_container_just_started(telemetry, now):
            return start_blocker
        if start_blocker is StartBlocker.PROBE_CONTAINER_RUNNING and has_running_probe_container(telemetry):
            return start_blocker
        if start_blocker is StartBlocker.RENTAL_CONTAINER_PRESENT and has_rental_container_on_idle_node(
            node, telemetry
        ):
            return start_blocker
        if start_blocker is StartBlocker.GPU_BUSY and has_busy_gpu(telemetry):
            return start_blocker
    return None


def is_docker_not_answering(telemetry: NodeTelemetryReading | None) -> bool:
    # a daemon too old to send the container list names no error and does not block
    return telemetry is not None and telemetry.containers is None and telemetry.docker_error is not None


def has_container_just_started(telemetry: NodeTelemetryReading | None, now: float) -> bool:
    # any container of the node, whatever its state; an unknown container list does not block
    if telemetry is None or telemetry.containers is None:
        return False
    for container in telemetry.containers:
        if container.started_at is None:
            continue
        if now - container.started_at.timestamp() < CONTAINER_JUST_STARTED_SECONDS:
            return True
    return False


def has_running_probe_container(telemetry: NodeTelemetryReading | None) -> bool:
    # a probe container that never ran or has exited is litter and does not block
    if telemetry is None or telemetry.containers is None:
        return False
    for container in telemetry.containers:
        if container.state == RUNNING_CONTAINER_STATE and container.name.startswith(PROBE_CONTAINER_NAME_PREFIXES):
            return True
    return False


def has_rental_container_on_idle_node(node: Node, telemetry: NodeTelemetryReading | None) -> bool:
    # the backend's rental list changes before the pod's container appears or is gone
    if node.is_rented or telemetry is None or telemetry.containers is None:
        return False
    for container in telemetry.containers:
        if container.name.startswith(POD_CONTAINER_PREFIX):
            return True
    return False


def has_busy_gpu(telemetry: NodeTelemetryReading | None) -> bool:
    # any card over the limits the wave's own GPU usage check has; a figure the driver did not report does not block
    if telemetry is None:
        return False
    for gpu in telemetry.gpus:
        if gpu.utilization_percent is not None and gpu.utilization_percent >= GPU_UTILIZATION_LIMIT:
            return True
        if gpu.memory_used_mib is None or not gpu.memory_total_mib:
            continue
        if gpu.memory_used_mib * 100 > GPU_MEMORY_UTILIZATION_LIMIT * gpu.memory_total_mib:
            return True
    return False


def is_disk_healthy(node: Node, rows: dict[tuple[str, str], CheckRow], now: float) -> bool:
    # both disk checks stand ok and were decided lately; no row yet, a failure or an old verdict is not healthy
    for disk_check in (DiskSpaceCheck, DiskPressureCheck):
        row = rows.get((node.executor_id, disk_check.name))
        if row is None or row.verdict is not Verdict.OK or row.verdict_at is None:
            return False
        if now - row.verdict_at > DISK_VERDICT_MAX_AGE_SECONDS:
            return False
    return True

"""DAH-8032: the rented pod reading, built from the document liumd sends, and the input of the rented pod rules."""

from datetime import UTC, datetime
from typing import Any

from pydantic import TypeAdapter
from scheduler.checks.base import CheckInput
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.rented_pod import (
    ReadRentedPod,
    RentedPodContainerReading,
    RentedPodInitProcessReading,
    RentedPodReading,
    RuntimeProcessReading,
)
from scheduler.targets import RentedPod
from scheduler_factories import build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

POD = RentedPod(
    pod_id="pod-1",
    executor_id="executor-1",
    node_ip_address="192.0.2.10",
    ssh_port=40022,
    container_name="container_pod-1",
)
POD_UID_BASE = 165536
INIT_START_TICKS = 500_000
CONTAINER_WIRE = {
    "name": "container_pod-1",
    "container_id": "3f4e5d6c7b8a",
    "state": "running",
    "init_pid": 4242,
    "created_at": "2026-12-09T10:00:00.123456789Z",
    "started_at": "2026-12-09T10:00:01.5Z",
    "cpuset_cpus": "",
    "nano_cpus": 8_000_000_000,
    "cpu_quota": 0,
    "cpu_period": 0,
    "oom_score_adj": 0,
    "rental_cpu_count_label": "8",
    "storage_opt_size": "100G",
}
INIT_PROCESS_WIRE = {
    "start_time_ticks": INIT_START_TICKS,
    "oom_score_adj": 0,
    "cgroup_cpuset_effective": "0-127",
    "cgroup_cpu_max_chain": ["800000 100000", "max 100000"],
    "uid_map_first_line": f"0     {POD_UID_BASE}      65536",
    "owner_uid_by_path": {
        "/": POD_UID_BASE,
        "/root": POD_UID_BASE,
        "/etc/sudoers": POD_UID_BASE,
        "/usr": POD_UID_BASE,
        "/usr/lib": POD_UID_BASE,
        "/usr/share": POD_UID_BASE,
        "/var/lib/dpkg": POD_UID_BASE,
    },
    "root_filesystem_total_bytes": 100 * 1024**3,
    "proc_sys_read_error": None,
}
SYSBOX_FS_WIRE = {"name": "sysbox-fs", "pid": 900, "parent_pid": 1, "start_time_ticks": 1000}


def build_rented_pod_wire(
    *, container_changes: dict | None = None, init_process_changes: dict | None = None, **changed_keys
) -> dict:
    # the document of a running sysbox pod on a host whose docker answered
    return {
        "is_container_present": True,
        "docker_error": None,
        "container": CONTAINER_WIRE | (container_changes or {}),
        "init_process": INIT_PROCESS_WIRE | (init_process_changes or {}),
        "runtime_processes": [SYSBOX_FS_WIRE],
        "has_sysbox_fs_binary": True,
        "boot_time_unix_seconds": 1_765_000_000,
        "clock_ticks_per_second": 100,
        **changed_keys,
    }


def build_rented_pod_check_input(
    rented_pod_wire: dict, *, memory: Any = None, executor_pid_mode: str = "host"
) -> CheckInput:
    # the input of a rented pod rule: the pod's reading beside the node's machine specs
    raw_machine_specs = build_raw_machine_specs() | {"data_executor_pid_mode": executor_pid_mode}
    readings = {
        ReadRentedPod: TypeAdapter(ReadRentedPod.reading_type).validate_python(rented_pod_wire),
        ReadMachineSpecs: build_machine_specs_reading(raw_machine_specs),
    }
    return build_check_input(readings, target=POD, memory=memory)


def test_the_wire_document_is_read_with_its_nested_parts():
    # Act
    reading = TypeAdapter(ReadRentedPod.reading_type).validate_python(build_rented_pod_wire())

    # Assert
    assert reading == RentedPodReading(
        is_container_present=True,
        docker_error=None,
        container=RentedPodContainerReading(
            **CONTAINER_WIRE
            | {
                "created_at": datetime(2026, 12, 9, 10, 0, 0, 123456, tzinfo=UTC),
                "started_at": datetime(2026, 12, 9, 10, 0, 1, 500000, tzinfo=UTC),
            }
        ),
        init_process=RentedPodInitProcessReading(**INIT_PROCESS_WIRE),
        runtime_processes=[RuntimeProcessReading(**SYSBOX_FS_WIRE)],
        has_sysbox_fs_binary=True,
        boot_time_unix_seconds=1_765_000_000,
        clock_ticks_per_second=100,
    )


def test_a_silent_docker_leaves_the_container_unknown():
    # Arrange
    wire = build_rented_pod_wire(
        is_container_present=None, docker_error="no answer within 10s", container=None, init_process=None
    )

    # Act
    reading = TypeAdapter(ReadRentedPod.reading_type).validate_python(wire)

    # Assert
    assert reading.is_container_present is None
    assert reading.container is None
    assert reading.docker_error == "no answer within 10s"


def test_the_command_carries_the_container_name_as_its_input():
    # Arrange / Act
    command = ReadRentedPod(container_name="container_pod-1")

    # Assert
    assert command.name == "read_rented_pod/1"
    assert command == ReadRentedPod(container_name="container_pod-1")
    assert command != ReadRentedPod(container_name="container_pod-2")

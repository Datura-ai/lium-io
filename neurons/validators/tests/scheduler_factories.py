"""DAH-8032: the input of a scheduler rule and a node telemetry reading, shared by the scheduler tests."""

import dataclasses
from datetime import UTC, datetime
from typing import Any

from scheduler.checks.base import Check, CheckInput, KnownVerdict
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import (
    ContainerReading,
    FilesystemSpaceReading,
    GpuTelemetryReading,
    NodeTelemetryReading,
)
from scheduler.storage import NodeBackendData
from scheduler.targets import Node, Target

CHECKED_AT = 1_765_000_000.0
NODE = Node(
    executor_id="executor-1",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.7",
    is_rented=False,
    rented_pods=(),
)
GPU_WIRE = {
    "index": 0,
    "uuid": "GPU-5f1c2d3e-4a5b-6c7d-8e9f-0a1b2c3d4e5f",
    "utilization_percent": 87,
    "memory_used_mib": 40960,
    "memory_total_mib": 81920,
    "temperature_celsius": 64,
    "power_draw_watts": 312.5,
    "power_limit_watts": 700.0,
}


def build_telemetry_wire(gpus: list[dict]) -> dict:
    # the telemetry document as the node sends it and as the backend gets it
    return {
        "boot_id": "0f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
        "uptime_seconds": 86400,
        "load_average_1m": 1.25,
        "memory_total_kb": 1056768000,
        "memory_available_kb": 812000000,
        "gpus": gpus,
    }


TELEMETRY_READING = NodeTelemetryReading(
    boot_id="0f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
    uptime_seconds=86400,
    load_average_1m=1.25,
    memory_total_kb=1056768000,
    memory_available_kb=812000000,
    gpus=(GpuTelemetryReading(**GPU_WIRE),),
)


FILESYSTEM_WIRE = {
    "total_bytes": 512_000_000_000,
    "free_bytes": 128_000_000_000,
    "total_inodes": 32_000_000,
    "free_inodes": 30_000_000,
}
CONTAINER_WIRE = {
    "name": "pod-1",
    "image": "x",
    "state": "running",
    "created_at": "2026-12-09T10:00:00.123456789Z",
    "started_at": "2026-12-09T10:00:01.5Z",
}
CONTAINER_READING = ContainerReading(
    name="pod-1",
    image="x",
    state="running",
    created_at=datetime(2026, 12, 9, 10, 0, 0, 123456, tzinfo=UTC),
    started_at=datetime(2026, 12, 9, 10, 0, 1, 500000, tzinfo=UTC),
)


def build_new_daemon_telemetry_wire(containers: list[dict] | None, docker_error: str | None = None) -> dict:
    # the telemetry document of a daemon that also sends the disk and container fields
    return {
        **build_telemetry_wire([GPU_WIRE]),
        "memory_dirty_bytes": 2097152,
        "memory_writeback_bytes": 524288,
        "root_filesystem": FILESYSTEM_WIRE,
        "docker_data_root_filesystem": FILESYSTEM_WIRE,
        "containers": containers,
        "docker_error": docker_error,
    }


NEW_DAEMON_TELEMETRY_READING = dataclasses.replace(
    TELEMETRY_READING,
    memory_dirty_bytes=2097152,
    memory_writeback_bytes=524288,
    root_filesystem=FilesystemSpaceReading(**FILESYSTEM_WIRE),
    docker_data_root_filesystem=FilesystemSpaceReading(**FILESYSTEM_WIRE),
    containers=(CONTAINER_READING,),
)


def build_telemetry_with_containers(containers: tuple[ContainerReading, ...] | None) -> NodeTelemetryReading:
    return dataclasses.replace(NEW_DAEMON_TELEMETRY_READING, containers=containers)


# a node the backend says nothing about
EMPTY_NODE_BACKEND_DATA = NodeBackendData(
    running_maintenance_window=None,
    gpu_splitting_min_count=None,
    rented_gpu_count=None,
    filler_ports=[],
    is_provider_banned_by_keys_or_executor_id=False,
    banned_gpu_uuids=[],
    banned_provider_gpu_uuids=[],
    retained_volume_pod_ids=[],
)


def build_check_input(
    readings: dict[type[Command], Any],
    *,
    target: Target = NODE,
    memory: Any = None,
    backend_data: NodeBackendData = EMPTY_NODE_BACKEND_DATA,
    checked_at: float = CHECKED_AT,
    known_verdicts: dict[type[Check], KnownVerdict] | None = None,
) -> CheckInput:
    # the one input of a rule, with a free node and an empty backend answer unless the test says otherwise
    return CheckInput(
        target=target,
        readings=readings,
        backend_data=backend_data,
        memory=memory,
        checked_at=checked_at,
        known_verdicts=known_verdicts or {},
    )

from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class RentedPodContainerReading:
    # the docker daemon's record of the container
    name: str
    container_id: str
    state: str
    # None for a container that is not running
    init_pid: int | None
    created_at: datetime | None
    started_at: datetime | None
    cpuset_cpus: str
    nano_cpus: int
    cpu_quota: int
    cpu_period: int
    oom_score_adj: int | None
    rental_cpu_count_label: str | None
    storage_opt_size: str | None


@dataclass(frozen=True)
class RentedPodInitProcessReading:
    # the container's init process as the kernel shows it; a file the node could not read is None
    start_time_ticks: int | None
    oom_score_adj: int | None
    cgroup_cpuset_effective: str | None
    # every cpu.max from the process's cgroup up to the root
    cgroup_cpu_max_chain: list[str]
    uid_map_first_line: str | None
    # a path the node could not read is absent
    owner_uid_by_path: dict[str, int]
    root_filesystem_total_bytes: int | None
    # None when the container's own /proc/sys file was read
    proc_sys_read_error: str | None


@dataclass(frozen=True)
class RuntimeProcessReading:
    name: str
    pid: int
    parent_pid: int
    start_time_ticks: int


@dataclass(frozen=True)
class RentedPodReading:
    # None when docker did not answer, `docker_error` says why; False when it has no such container
    is_container_present: bool | None
    docker_error: str | None
    container: RentedPodContainerReading | None
    # None when the container has no init process or the node's session does not see it
    init_process: RentedPodInitProcessReading | None
    runtime_processes: list[RuntimeProcessReading]
    has_sysbox_fs_binary: bool
    boot_time_unix_seconds: int | None
    clock_ticks_per_second: int


@dataclass(frozen=True)
class ReadRentedPod(NodeCommand):
    # runs on the node through liumd: the daemon's inspect and the init process's /proc files, nothing in the pod
    active_worker_seconds = 0
    name: ClassVar[str] = "read_rented_pod/1"
    reading_type: ClassVar[type] = RentedPodReading
    container_name: str

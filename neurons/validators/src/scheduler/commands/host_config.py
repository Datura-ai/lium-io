from dataclasses import dataclass
from typing import ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class RentalNetworkReading:
    # False when the daemon answered that it has no such network
    is_present: bool
    driver: str | None
    options: dict[str, str]


@dataclass(frozen=True)
class HostConfigReading:
    login_uid: int
    # the trimmed text of the kernel's pid_max file, not parsed on the node
    kernel_pid_max: str
    # the two fields below are None when docker did not answer; `docker_error` says why
    docker_cpu_count: int | None
    rental_network: RentalNetworkReading | None
    docker_error: str | None


@dataclass(frozen=True)
class ReadHostConfig(NodeCommand):
    # runs on the node through liumd; raw values only, each check judges its own
    active_worker_seconds = 0
    name: ClassVar[str] = "read_host_config/1"
    reading_type: ClassVar[type] = HostConfigReading

"""What the rented pod checks share: whether the pod's reading can be judged, and when a host runtime started."""

from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.pid_host_required import HOST_PID_MODE
from scheduler.commands.machine_specs import MachineSpecsReading
from scheduler.commands.rented_pod import RentedPodContainerReading, RentedPodInitProcessReading, RentedPodReading

RUNNING_CONTAINER_STATE = "running"


class RentedPodUnread(StrEnum):
    DOCKER_NOT_ANSWERING = "docker_not_answering"
    CONTAINER_NOT_RUNNING = "container_not_running"
    NOT_HOST_PID_MODE = "not_host_pid_mode"
    INIT_PROCESS_NOT_VISIBLE = "init_process_not_visible"


@dataclass(frozen=True)
class RunningRentedPod:
    container: RentedPodContainerReading
    init_process: RentedPodInitProcessReading


def get_running_container_or_unread(rented_pod: RentedPodReading) -> RentedPodContainerReading | RentedPodUnread:
    # the container when docker described a running one, else why there is none to judge
    if rented_pod.is_container_present is None:
        return RentedPodUnread.DOCKER_NOT_ANSWERING
    if rented_pod.container is None or rented_pod.container.state != RUNNING_CONTAINER_STATE:
        return RentedPodUnread.CONTAINER_NOT_RUNNING
    return rented_pod.container


def get_running_pod_or_unread(
    rented_pod: RentedPodReading, machine_specs: MachineSpecsReading
) -> RunningRentedPod | RentedPodUnread:
    # a running container with its init process when that reading is the pod's own, else why it is not
    container = get_running_container_or_unread(rented_pod)
    if isinstance(container, RentedPodUnread):
        return container
    # in a private PID namespace the pod's host pid names another process, or none
    if machine_specs.specs.get("executor_pid_mode") != HOST_PID_MODE:
        return RentedPodUnread.NOT_HOST_PID_MODE
    if rented_pod.init_process is None:
        return RentedPodUnread.INIT_PROCESS_NOT_VISIBLE
    return RunningRentedPod(container=container, init_process=rented_pod.init_process)


def get_latest_start_ticks_of_runtime(rented_pod: RentedPodReading, runtime_name: str) -> int | None:
    # None when no such process runs; a child of the same daemon is its helper, not a restart of it
    daemon_pids = {process.pid for process in rented_pod.runtime_processes if process.name == runtime_name}
    start_ticks = [
        process.start_time_ticks
        for process in rented_pod.runtime_processes
        if process.name == runtime_name and process.parent_pid not in daemon_pids
    ]
    return max(start_ticks, default=None)

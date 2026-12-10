from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.rented_pod_init_process import (
    RentedPodUnread,
    RunningRentedPod,
    get_latest_start_ticks_of_runtime,
    get_running_pod_or_unread,
)
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.rented_pod import ReadRentedPod, RentedPodInitProcessReading, RentedPodReading
from scheduler.targets import RentedPod
from services.task.checks.rented_pod_ownership import (
    BOOT_TIME_UNCERTAINTY_SECONDS,
    CONTAINER_RESTART_AFTER_BOOT_SECONDS,
    MAY_BE_REVERTED_NEXT,
    REVERTED_FIRST,
    RUNTIME_PROCESSES,
)

ROOT_PATH = "/"
UID_MAP_FIELD_COUNT = 3


class RentedPodOwnershipReason(StrEnum):
    SHIFTED = "shifted"
    SHIFTED_AFTER_CONTAINER_RESTART = "shifted_after_container_restart"
    BEING_HANDED_BACK = "being_handed_back"
    UID_MAP_NOT_READ = "uid_map_not_read"
    ROOT_OWNER_NOT_READ = "root_owner_not_read"


@dataclass(frozen=True)
class RentedPodOwnershipMemory:
    # the hand-back shape was read since the last clean read
    was_seen_being_handed_back: bool = False


@dataclass(frozen=True)
class UidMap:
    # the pod's user namespace: its uid 0 is the host's `host_base_uid`
    host_base_uid: int
    uid_count: int


@dataclass(frozen=True)
class RestartedRuntime:
    name: str
    started_at: datetime | None


@dataclass(frozen=True)
class RentedPodOwnershipEvidence:
    uid_map: UidMap | None
    owner_uid_by_path: dict[str, int]
    paths_outside_namespace: list[str]
    runtimes_restarted_under_pod: list[RestartedRuntime]


class RentedPodOwnershipCheck(Check):
    name = "rented_pod_ownership"
    # reads only, and the machine specs it needs are already read by this family
    family = Family.READS
    target_kind = TargetKind.RENTED_POD
    memory_type = RentedPodOwnershipMemory

    def get_needed_commands(self, target: RentedPod) -> list[Command]:
        return [ReadRentedPod(container_name=target.container_name), ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the host owners of one running pod's system files against the pod's user namespace
        rented_pod: RentedPodReading = check_input.readings[ReadRentedPod]
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        memory: RentedPodOwnershipMemory = check_input.memory or RentedPodOwnershipMemory()
        running_pod = get_running_pod_or_unread(rented_pod, machine_specs)
        if isinstance(running_pod, RentedPodUnread):
            return Decision(Verdict.UNKNOWN, reason=running_pod, next_memory=memory)
        init_process = running_pod.init_process
        uid_map = parse_uid_map(init_process.uid_map_first_line)
        owner_uid_by_path = init_process.owner_uid_by_path
        paths_outside_namespace = get_paths_outside_namespace(uid_map, owner_uid_by_path)
        evidence = RentedPodOwnershipEvidence(
            uid_map=uid_map,
            owner_uid_by_path=owner_uid_by_path,
            paths_outside_namespace=paths_outside_namespace,
            runtimes_restarted_under_pod=get_runtimes_restarted_under_pod(rented_pod, init_process),
        )
        if uid_map is None:
            return Decision(
                Verdict.UNKNOWN, reason=RentedPodOwnershipReason.UID_MAP_NOT_READ, next_memory=memory, evidence=evidence
            )
        # a pod without its own user namespace has nothing outside it
        if uid_map.host_base_uid == 0:
            return Decision(Verdict.OK, next_memory=RentedPodOwnershipMemory(), evidence=evidence)
        if not paths_outside_namespace:
            # one shifted path proves the fault; without one, an unread root is unknown, not healthy
            if ROOT_PATH not in owner_uid_by_path:
                return Decision(
                    Verdict.UNKNOWN,
                    reason=RentedPodOwnershipReason.ROOT_OWNER_NOT_READ,
                    next_memory=memory,
                    evidence=evidence,
                )
            return Decision(Verdict.OK, next_memory=RentedPodOwnershipMemory(), evidence=evidence)
        is_being_handed_back = is_hand_back_shape(owner_uid_by_path, paths_outside_namespace)
        if is_being_handed_back and not memory.was_seen_being_handed_back:
            # a stopping pod looks like this for a moment: judged on the next read
            return Decision(
                Verdict.UNKNOWN,
                reason=RentedPodOwnershipReason.BEING_HANDED_BACK,
                next_memory=RentedPodOwnershipMemory(was_seen_being_handed_back=True),
                evidence=evidence,
            )
        shift_reason = get_shift_reason(rented_pod, running_pod)
        return Decision(Verdict.FAILED, reason=shift_reason, next_memory=memory, evidence=evidence)


def parse_uid_map(uid_map_first_line: str | None) -> UidMap | None:
    # "<uid in the pod> <uid on the host> <count>"; None unless it maps the pod's uid 0
    fields = (uid_map_first_line or "").split()
    if len(fields) != UID_MAP_FIELD_COUNT:
        return None
    is_every_field_a_number = all(field.isascii() and field.isdigit() for field in fields)
    if not is_every_field_a_number or int(fields[0]) != 0:
        return None
    return UidMap(host_base_uid=int(fields[1]), uid_count=int(fields[2]))


def get_paths_outside_namespace(uid_map: UidMap | None, owner_uid_by_path: dict[str, int]) -> list[str]:
    # the read paths whose host owner is not a uid of the pod
    if uid_map is None or uid_map.host_base_uid == 0:
        return []
    last_uid = uid_map.host_base_uid + uid_map.uid_count
    return sorted(
        path for path, owner_uid in owner_uid_by_path.items() if not uid_map.host_base_uid <= owner_uid < last_uid
    )


def is_hand_back_shape(owner_uid_by_path: dict[str, int], paths_outside_namespace: list[str]) -> bool:
    # what a stopping pod's hand-back leaves: only the top directories at host root, the rest still the pod's
    outside = set(paths_outside_namespace)
    is_top_directories_only = set(REVERTED_FIRST) <= outside <= set(REVERTED_FIRST + MAY_BE_REVERTED_NEXT)
    is_every_outside_path_host_root = all(owner_uid_by_path[path] == 0 for path in paths_outside_namespace)
    return is_top_directories_only and is_every_outside_path_host_root and len(owner_uid_by_path) > len(outside)


def get_shift_reason(rented_pod: RentedPodReading, running_pod: RunningRentedPod) -> RentedPodOwnershipReason:
    # whether the container came back with the host or was created or restarted on the running host
    created_at = running_pod.container.created_at
    boot_time = rented_pod.boot_time_unix_seconds
    if created_at is not None and boot_time is not None:
        was_created_before_boot = created_at.timestamp() <= boot_time + BOOT_TIME_UNCERTAINTY_SECONDS
        if was_created_before_boot:
            return RentedPodOwnershipReason.SHIFTED
        return RentedPodOwnershipReason.SHIFTED_AFTER_CONTAINER_RESTART
    init_start_ticks = running_pod.init_process.start_time_ticks
    if init_start_ticks is None:
        return RentedPodOwnershipReason.SHIFTED
    started_seconds_after_boot = init_start_ticks / rented_pod.clock_ticks_per_second
    if started_seconds_after_boot >= CONTAINER_RESTART_AFTER_BOOT_SECONDS:
        return RentedPodOwnershipReason.SHIFTED_AFTER_CONTAINER_RESTART
    return RentedPodOwnershipReason.SHIFTED


def get_runtimes_restarted_under_pod(
    rented_pod: RentedPodReading, init_process: RentedPodInitProcessReading
) -> list[RestartedRuntime]:
    # the host runtimes that started after the pod's init; an unread start time names none
    init_start_ticks = init_process.start_time_ticks
    if init_start_ticks is None:
        return []
    restarted_runtimes: list[RestartedRuntime] = []
    for runtime_name in RUNTIME_PROCESSES:
        runtime_start_ticks = get_latest_start_ticks_of_runtime(rented_pod, runtime_name)
        if runtime_start_ticks is None or runtime_start_ticks <= init_start_ticks:
            continue
        started_at = None
        if rented_pod.boot_time_unix_seconds is not None:
            started_seconds_after_boot = runtime_start_ticks // rented_pod.clock_ticks_per_second
            started_at = datetime.fromtimestamp(rented_pod.boot_time_unix_seconds + started_seconds_after_boot, UTC)
        restarted_runtimes.append(RestartedRuntime(name=runtime_name, started_at=started_at))
    return restarted_runtimes

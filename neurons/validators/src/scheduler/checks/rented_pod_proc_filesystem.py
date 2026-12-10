from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.rented_pod_init_process import (
    RentedPodUnread,
    get_latest_start_ticks_of_runtime,
    get_running_pod_or_unread,
)
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.rented_pod import ReadRentedPod, RentedPodInitProcessReading, RentedPodReading
from scheduler.targets import RentedPod

SYSBOX_FS_PROCESS_NAME = "sysbox-fs"
# the kernel's text for a FUSE mount whose server is gone
NOT_CONNECTED_ERROR_TEXT = "not connected"
ERROR_TEXT_MAX_CHARS = 300


class RentedPodProcFilesystemReason(StrEnum):
    PROC_FUSE_DISCONNECTED = "proc_fuse_disconnected"
    PROC_SYS_NOT_READ = "proc_sys_not_read"


@dataclass(frozen=True)
class RentedPodProcFilesystemEvidence:
    proc_sys_read_error: str | None
    has_sysbox_fs_restarted_under_pod: bool


class RentedPodProcFilesystemCheck(Check):
    name = "rented_pod_proc_filesystem"
    # reads only, and the machine specs it needs are already read by this family
    family = Family.READS
    target_kind = TargetKind.RENTED_POD

    def get_needed_commands(self, target: RentedPod) -> list[Command]:
        return [ReadRentedPod(container_name=target.container_name), ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # whether one running pod's own /proc/sys still answers, read from the host side
        rented_pod: RentedPodReading = check_input.readings[ReadRentedPod]
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        running_pod = get_running_pod_or_unread(rented_pod, machine_specs)
        if isinstance(running_pod, RentedPodUnread):
            return Decision(Verdict.UNKNOWN, reason=running_pod)
        init_process = running_pod.init_process
        proc_sys_read_error = init_process.proc_sys_read_error
        evidence = RentedPodProcFilesystemEvidence(
            proc_sys_read_error=(proc_sys_read_error or "")[:ERROR_TEXT_MAX_CHARS] or None,
            has_sysbox_fs_restarted_under_pod=has_sysbox_fs_restarted_under_pod(rented_pod, init_process),
        )
        if proc_sys_read_error is None:
            return Decision(Verdict.OK, evidence=evidence)
        if NOT_CONNECTED_ERROR_TEXT not in proc_sys_read_error:
            return Decision(Verdict.UNKNOWN, reason=RentedPodProcFilesystemReason.PROC_SYS_NOT_READ, evidence=evidence)
        # a renter can break their own mount; only with the host's sysbox-fs gone from under the pod is it the host's
        if evidence.has_sysbox_fs_restarted_under_pod:
            return Decision(
                Verdict.FAILED, reason=RentedPodProcFilesystemReason.PROC_FUSE_DISCONNECTED, evidence=evidence
            )
        return Decision(Verdict.OK, evidence=evidence)


def has_sysbox_fs_restarted_under_pod(rented_pod: RentedPodReading, init_process: RentedPodInitProcessReading) -> bool:
    # the host's sysbox-fs started after the pod's init, or is installed and not running
    sysbox_fs_start_ticks = get_latest_start_ticks_of_runtime(rented_pod, SYSBOX_FS_PROCESS_NAME)
    if sysbox_fs_start_ticks is None:
        return rented_pod.has_sysbox_fs_binary
    init_start_ticks = init_process.start_time_ticks
    return init_start_ticks is not None and sysbox_fs_start_ticks > init_start_ticks

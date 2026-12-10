from dataclasses import replace
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.rented_pod_init_process import (
    RentedPodUnread,
    get_running_pod_or_unread,
    get_running_container_or_unread,
)
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.rented_pod import (
    ReadRentedPod,
    RentedPodContainerReading,
    RentedPodInitProcessReading,
    RentedPodReading,
)
from scheduler.targets import RentedPod
from services.const import RENTAL_CPU_COUNT_LABEL
from services.task.checks.cpu_truth import advertised_cpu_count_in_specs
from services.task.checks.rented_pod_resources import SCORED_FINDINGS, InspectedPod, PodVerdict, _cpu_max_cpus, judge_pod


class RentedPodResourcesReason(StrEnum):
    RESOURCES_REDUCED = "resources_reduced"


class RentedPodResourcesCheck(Check):
    name = "rented_pod_resources"
    # reads only, and the machine specs it needs are already read by this family
    family = Family.READS
    target_kind = TargetKind.RENTED_POD

    def get_needed_commands(self, target: RentedPod) -> list[Command]:
        return [ReadRentedPod(container_name=target.container_name), ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # one running pod's CPU limits, as docker records them and as its cgroup applies them
        rented_pod: RentedPodReading = check_input.readings[ReadRentedPod]
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        container = get_running_container_or_unread(rented_pod)
        if isinstance(container, RentedPodUnread):
            return Decision(Verdict.UNKNOWN, reason=container)
        running_pod = get_running_pod_or_unread(rented_pod, machine_specs)
        # without the pod's own init process the docker record alone is judged
        init_process = None if isinstance(running_pod, RentedPodUnread) else running_pod.init_process
        inspected_pod = build_inspected_pod(container, init_process)
        evidence: PodVerdict = judge_pod(inspected_pod, advertised_cpu_count_in_specs(machine_specs.specs))
        has_scored_finding = any(finding in SCORED_FINDINGS for finding in evidence.findings)
        if has_scored_finding:
            return Decision(Verdict.FAILED, reason=RentedPodResourcesReason.RESOURCES_REDUCED, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)


def build_inspected_pod(
    container: RentedPodContainerReading, init_process: RentedPodInitProcessReading | None
) -> InspectedPod:
    # the reading in the shape the wave's rule judges
    inspected_pod = InspectedPod(
        name=container.name,
        cpuset=container.cpuset_cpus,
        nano_cpus=container.nano_cpus,
        cpu_quota=container.cpu_quota,
        cpu_period=max(container.cpu_period, 0),
        oom_score_adj_deployed=container.oom_score_adj,
        pid=container.init_pid or 0,
        labels={RENTAL_CPU_COUNT_LABEL: container.rental_cpu_count_label},
    )
    if init_process is None:
        return inspected_pod
    return replace(
        inspected_pod,
        init_oom_score_adj=init_process.oom_score_adj,
        cgroup_cpuset=init_process.cgroup_cpuset_effective or "",
        cgroup_quota_cpus=_cpu_max_cpus(";".join(init_process.cgroup_cpu_max_chain)),
    )

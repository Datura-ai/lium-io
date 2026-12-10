from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.rented_pod_network import ReadRentedPodNetwork
from scheduler.targets import RentedPod
from services.task.checks.rented_pod_network import summary_message


class RentedPodNetworkCheck(Check):
    name = "rented_pod_network"
    family = Family.READS
    target_kind = TargetKind.RENTED_POD

    def get_needed_commands(self, target: RentedPod) -> list[Command]:
        return [ReadRentedPodNetwork(target.container_name)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A network summary is tied to the container the rental snapshot identifies.
        reading = check_input.readings[ReadRentedPodNetwork]
        pod = check_input.target
        if not reading.container_id or reading.container_name != pod.container_name or (
            pod.container_id and pod.container_id != reading.container_id
        ):
            return Decision(Verdict.UNKNOWN, reason="container_unconfirmed")
        if reading.source is None or reading.summary is None:
            return Decision(Verdict.UNKNOWN, reason="no_network_summary")
        summary = {"container": pod.container_name, **reading.summary.model_dump(exclude_none=True)}
        return Decision(Verdict.OK, reason=summary_message([summary]).reason, evidence={
            "pods": [summary], "source": reading.source, "truncated": reading.truncated,
        })

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import ReadNodeTelemetry
from scheduler.targets import Node
from services.container_cleanup import RENTED_LIST_EMPTY, RENTED_LIST_UNAVAILABLE


class StaleContainerCleanupCheck(Check):
    name = "stale_container_cleanup"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadNodeTelemetry()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A workload listed under another registration is also protected on this node.
        protected = check_input.target.fleet_protected_containers
        if protected is None:
            return Decision(Verdict.UNKNOWN, reason=RENTED_LIST_UNAVAILABLE)
        if not protected:
            return Decision(Verdict.UNKNOWN, reason=RENTED_LIST_EMPTY)
        containers = check_input.readings[ReadNodeTelemetry].containers
        if containers is None:
            return Decision(Verdict.UNKNOWN, reason="container_list_unavailable")
        present = sorted(protected.intersection(container.name for container in containers))
        return Decision(Verdict.UNKNOWN, reason="requires_workload_history_and_backend_confirmation",
                        evidence={"protected_on_node": present})

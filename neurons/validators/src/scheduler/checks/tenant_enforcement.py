from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import ReadNodeTelemetry
from scheduler.targets import Node
from services.task.messages import TenantEnforcementMessages


class TenantEnforcementCheck(Check):
    name = "tenant_enforcement"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadNodeTelemetry()] if target.is_rented else []

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # The backend owns the rental list. Docker independently reports each visible named pod.
        node = check_input.target
        if node.rental_snapshot_at is None or node.rental_registration_conflict:
            return Decision(Verdict.UNKNOWN, reason="rental_ownership_unconfirmed")
        if not node.is_rented or not node.rental_pod_ids:
            return Decision(Verdict.OK, reason=TenantEnforcementMessages.NOT_RENTED.reason)
        telemetry = check_input.readings[ReadNodeTelemetry]
        if telemetry.docker_error or telemetry.containers is None:
            return Decision(Verdict.UNKNOWN, reason="container_list_unavailable")
        by_name = {container.name: container.state for container in telemetry.containers}
        pod_states = dict.fromkeys(sorted(node.rental_pod_ids), "unknown")
        for pod in node.rented_pods:
            if pod.pod_id in pod_states:
                pod_states[pod.pod_id] = by_name.get(pod.container_name, "absent")
        return Decision(Verdict.UNKNOWN, reason="requires_tenant_verification", evidence={"pod_states": pod_states})

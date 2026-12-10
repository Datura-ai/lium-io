from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import ReadNodeTelemetry
from scheduler.targets import Node
from services.task.messages import RentalVerificationMessages


class RentalVerificationCheck(Check):
    name = "rental_verification"
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadNodeTelemetry()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # Match every backend-owned filler to a running container before judging the node.
        backend = check_input.backend_data
        if backend.filler_killed_at_create is True:
            return Decision(Verdict.FAILED, reason=RentalVerificationMessages.FILLER_KILLED_AT_CREATE.reason)
        if backend.filler_killed_at_create is None or backend.filler_containers is None:
            return Decision(Verdict.UNKNOWN, reason="filler_state_unavailable")
        if not backend.filler_containers:
            return Decision(Verdict.UNKNOWN, reason="requires_backend_rental_health_check")
        telemetry = check_input.readings[ReadNodeTelemetry]
        if telemetry.docker_error or telemetry.containers is None:
            return Decision(Verdict.UNKNOWN, reason="container_list_unavailable")
        running = {container.name for container in telemetry.containers if container.state == "running"}
        missing = sorted(set(backend.filler_containers) - running)
        if missing:
            return Decision(Verdict.UNKNOWN, reason="requires_live_filler_recheck", evidence={"missing": missing})
        return Decision(Verdict.OK, reason=RentalVerificationMessages.FILLER_VERIFIED.reason,
                        evidence={"containers": sorted(backend.filler_containers)})

from scheduler.checks.base import CheckInput, Decision, Family, Verdict
from scheduler.checks.rental_network import RentalNetworkCheck
from scheduler.commands.base import Command
from scheduler.targets import Node
from services.task.messages import RentalProbeMessages


class RentalProbeCheck(RentalNetworkCheck):
    name = "rental_probe"
    family = Family.READS

    def get_needed_commands(self, target: Node) -> list[Command]:
        if target.is_rented and target.rental_pod_ids:
            return []
        return super().get_needed_commands(target)

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A renter or a measured unusable network settles whether an independent probe may start.
        node = check_input.target
        if node.rental_snapshot_at is None or node.rental_registration_conflict:
            return Decision(Verdict.UNKNOWN, reason="rental_ownership_unconfirmed")
        if node.is_rented and node.rental_pod_ids:
            return Decision(Verdict.OK, reason=RentalProbeMessages.SKIPPED.reason,
                            evidence={"reason": "rented", "pods": sorted(node.rental_pod_ids)})
        network = super().decide_verdict(check_input)
        if network.verdict == Verdict.FAILED:
            return Decision(Verdict.UNKNOWN, reason="rental_network_unusable")
        if network.verdict == Verdict.UNKNOWN:
            return Decision(Verdict.UNKNOWN, reason="rental_network_unreadable")
        return Decision(Verdict.UNKNOWN, reason="requires_independent_rental_probe")
